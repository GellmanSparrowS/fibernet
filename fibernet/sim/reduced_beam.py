"""engine2: numpy mass-spring core with bending + contact + energy bookkeeping.

Physics model (all tunables in Engine2Config):
  axial   : springs on graph edges, F = k * (L-L0)/L0          (fibernet-consistent)
  bending : next-nearest springs on degree-2 nodes (discretized beam bending;
            degree-2 nodes are points where a single fiber passes through)
  contact : pairwise repulsion for non-neighbour nodes closer than r_contact
Boundary: left 10% percentile nodes fixed, right 10% displaced (fibernet grip).
"""
from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral
import time

import numpy as np


@dataclass
class Engine2Config:
    """Reduced-model controls, validated again when a mutable config is used.

    Real-valued controls must be finite scalars (at most float64 precision);
    step counts must be integers and feature switches must be booleans.
    Stretch, contact radius and timestep are positive; stiffnesses and drag
    are nonnegative. Ramp fraction is in [0, 1], grip fraction is nonnegative.
    Counts are positive except n_increments=0 selects the dynamic ramp.
    """

    target_stretch: float = 2.0
    stiffness: float = 1.0e5
    k_bend_frac: float = 0.25      # k_bend = k_bend_frac * stiffness
    k_contact: float = 2.0e5
    r_contact: float = 0.8
    use_bending: bool = True
    use_contact: bool = True
    dt: float = 1.0e-5
    drag: float = 1500.0           # v *= exp(-drag*dt) each step
    num_steps: int = 16000
    save_interval: int = 1000
    ramp_fraction: float = 0.2
    n_increments: int = 0      # >0: quasi-static increments (affine predictor + relaxation); 0 = legacy ramp dynamics
    contact_rebuild: int = 100     # rebuild contact candidates every N steps
    grip_pct: float = 0.05   # width fraction clamped at each end

    def __post_init__(self):
        _validate_config(self)


def _validate_config(cfg):
    """Reject malformed controls before geometry, contact or time integration."""
    real_fields = ("target_stretch", "stiffness", "k_bend_frac", "k_contact",
                   "r_contact", "dt", "drag", "ramp_fraction", "grip_pct")
    count_fields = ("num_steps", "save_interval", "n_increments", "contact_rebuild")
    switch_fields = ("use_bending", "use_contact")
    for name in real_fields:
        value = getattr(cfg, name)
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))):
            raise ValueError(f"{name} must be a finite real scalar")
        if isinstance(value, np.floating) and value.dtype.itemsize > 8:
            raise ValueError(f"{name} supports floating scalars up to float64 precision")
        try:
            finite = isfinite(value)
        except (TypeError, OverflowError):
            finite = False
        if not finite:
            raise ValueError(f"{name} must be a finite real scalar")

    for name in ("target_stretch", "r_contact", "dt"):
        if getattr(cfg, name) <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ("stiffness", "k_bend_frac", "k_contact", "drag"):
        if getattr(cfg, name) < 0:
            raise ValueError(f"{name} must be nonnegative")
    if not 0 <= cfg.ramp_fraction <= 1:
        raise ValueError("ramp_fraction must be between 0 and 1")
    if cfg.grip_pct < 0:
        raise ValueError("grip_pct must be nonnegative")

    for name in count_fields:
        value = getattr(cfg, name)
        minimum = 0 if name == "n_increments" else 1
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral) or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name in switch_fields:
        if not isinstance(getattr(cfg, name), (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean")

    # Admit into the solver's float64 arithmetic, rather than letting a
    # float16/32 scalar downcast a coefficient product before array math.
    # Native scalar metadata also survives the desktop JSON cache path.
    # Do this only after all fields have passed, so rejection is atomic.
    for name in real_fields:
        setattr(cfg, name, float(getattr(cfg, name)))
    for name in count_fields:
        setattr(cfg, name, int(getattr(cfg, name)))
    for name in switch_fields:
        setattr(cfg, name, bool(getattr(cfg, name)))


@dataclass
class Engine2Result:
    frames_xy: np.ndarray
    edges: np.ndarray
    edge_rest: np.ndarray
    edge_strain: np.ndarray
    strain_levels: np.ndarray
    force_curve: np.ndarray
    left_nodes: np.ndarray
    right_nodes: np.ndarray
    energies: dict                 # axial/bend/contact/kinetic/work (F,)
    contact_pairs_last: np.ndarray
    contact_frames: list
    contact_counts: np.ndarray
    metadata: dict

    @property
    def n_frames(self):
        return int(self.frames_xy.shape[0])

    @property
    def n_edges(self):
        return int(self.edges.shape[0])


def _grips(x: np.ndarray, pct: float):
    """Grip bands as a WIDTH fraction of the sample, not a node count.

    The old rule took the pct*N lowest/highest x by argsort order, which
    split columns of equal x arbitrarily (a 3x3 square gripped 13 of the
    19 nodes of its end column), leaving part of a clamped boundary free.
    A width band always takes whole columns and stays symmetric.
    """
    lo, hi = float(x.min()), float(x.max())
    span = hi - lo
    if span <= 1e-12:
        return (np.arange(len(x), dtype=np.int32),
                np.zeros(0, dtype=np.int32))
    t = float(pct) * span
    left = np.flatnonzero(x <= lo + t).astype(np.int32)
    right = np.flatnonzero(x >= hi - t).astype(np.int32)
    if not len(left):
        left = np.array([int(np.argmin(x))], dtype=np.int32)
    if not len(right):
        right = np.array([int(np.argmax(x))], dtype=np.int32)
    if len(np.intersect1d(left, right)):
        mid = 0.5 * (lo + hi)
        left = np.flatnonzero(x < mid).astype(np.int32)
        right = np.flatnonzero(x >= mid).astype(np.int32)
    return left, right


def _degree2_triplets(edges: np.ndarray, n: int):
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    trips = []
    for v in range(n):
        if len(adj[v]) == 2:
            a, c = sorted(adj[v])
            trips.append((a, v, c))
    return np.array(trips, dtype=np.int64).reshape(-1, 3) if trips else \
        np.zeros((0, 3), dtype=np.int64)


def _excluded_pairs(edges, trips, n):
    ex = set()
    for a, b in edges:
        ex.add((min(int(a), int(b)), max(int(a), int(b))))
    for a, b, c in trips:
        ex.add((min(int(a), int(c)), max(int(a), int(c))))
    return ex


def _validate_planar_geometry(graph, positions):
    """Admit an XY-plane graph before simulation or a cached-result lookup."""
    if (positions.ndim != 2 or positions.shape[1] not in (2, 3)
            or not np.isfinite(positions).all()):
        raise ValueError('reduced simulation requires finite (N,2) or (N,3) node positions')
    if (positions.shape[1] == 3 and len(positions)
            and np.any(positions[:, 2] != positions[0, 2])):
        raise ValueError(
            'the reduced solver supports one XY plane only; nonplanar 3-D '
            'geometry requires a 3-D solver and is not projected automatically')
    for edge in graph.edges.values():
        if edge.internal_points is not None and np.size(edge.internal_points):
            raise ValueError(
                'the reduced solver does not consume edge internal_points; '
                'subdivide each curved fiber into actual graph nodes and '
                'straight edges before simulation')


class Engine2:
    def __init__(self, graph, cfg: Engine2Config = None):
        self.cfg = cfg or Engine2Config()
        _validate_config(self.cfg)
        positions = np.asarray(graph.node_positions(), dtype=np.float64)
        _validate_planar_geometry(graph, positions)
        pos = positions[:, :2]
        # Graph endpoints are node IDs; array rows follow sorted node IDs.
        # Deleting a node need not renumber the remaining graph.
        self.node_ids = sorted(graph.nodes)
        self.edge_ids = list(graph.edges)
        node_index = {node_id: i for i, node_id in enumerate(self.node_ids)}
        edges = np.searchsorted(self.node_ids, graph.edge_array()).astype(
            np.int64, copy=False).reshape(-1, 2)
        if len(pos) < 2 or not len(edges):
            raise ValueError('simulation requires at least two nodes and one fiber')
        self.n = pos.shape[0]
        self.pos0 = pos
        self.edges = edges
        self.ea, self.eb = edges[:, 0], edges[:, 1]
        self.rest = np.linalg.norm(pos[self.eb] - pos[self.ea], axis=1)
        if not np.isfinite(pos).all() or np.any(self.rest <= 1e-10):
            raise ValueError('simulation requires finite, nonzero fiber segments')
        self.trips = _degree2_triplets(edges, self.n)
        extra = graph.metadata.get('weld_triplets', [])
        if len(extra):
            extra = np.asarray(extra)
            if extra.ndim != 2 or extra.shape[1] != 3:
                raise ValueError('weld_triplets must contain three existing node IDs per row')
            try:
                mapped = np.asarray([[node_index[node] for node in trip]
                                     for trip in extra], dtype=np.int64)
            except (KeyError, TypeError) as exc:
                raise ValueError('weld_triplets must reference existing node IDs') from exc
            self.trips = np.unique(np.concatenate([self.trips, mapped]), axis=0)
        if len(self.trips):
            chord = np.linalg.norm(pos[self.trips[:,2]]-pos[self.trips[:,0]],axis=1)
            # Coincident independent return fibers do not define a bending chord.
            self.trips = self.trips[chord > 1e-9]
        if len(self.trips):
            self.na, self.nb, self.nc = (self.trips[:, 0], self.trips[:, 1],
                                         self.trips[:, 2])
            self.nnn_rest = np.linalg.norm(pos[self.nc] - pos[self.na], axis=1)
        else:
            self.na = self.nb = self.nc = np.zeros(0, dtype=np.int64)
            self.nnn_rest = np.zeros(0)
        self.excluded = _excluded_pairs(edges, self.trips, self.n)
        n = self.n
        self._excl_codes = np.array(
            sorted(i * n + j for i, j in self.excluded), dtype=np.int64)
        self.left, self.right = _grips(pos[:, 0], self.cfg.grip_pct)
        self._right_disp0 = pos[self.right].copy()
        # pairs already in contact in the as-printed state never count as
        # NEW contact events (they are part of the manufactured structure)
        initial_radius = 1.2 * self.cfg.r_contact
        all_cand = (self._contact_candidates(pos, search_radius=initial_radius)
                    if self.cfg.use_contact else np.empty((0, 2), dtype=np.int64))
        if len(all_cand):
            d0 = np.linalg.norm(pos[all_cand[:, 1]] - pos[all_cand[:, 0]],
                                axis=1)
            self._rest_close = set(
                tuple(pair) for pair, dd in zip(all_cand, d0)
                if dd < initial_radius)
        else:
            self._rest_close = set()
        self._rest_codes = np.array(
            sorted(int(i) * n + int(j) for i, j in self._rest_close),
            dtype=np.int64)
        self._geometry_controls = (self.cfg.grip_pct, self.cfg.use_contact, self.cfg.r_contact)

    # ---------------- contact candidates ----------------
    def _contact_candidates(self, pos, fresh=False, *, search_radius=None):
        """Non-neighbour pairs closer than r_contact (uniform grid, vectorized).

        Same pair SET as the previous per-point dict scan, but the join over
        the 3x3 cell neighbourhood is done with searchsorted + repeat, so the
        cost is O(n log n) in C instead of O(n * neighbours) in Python.
        Pairs come back sorted by (i, j) which makes the order canonical.
        """
        if not np.isfinite(pos).all():
            raise FloatingPointError('simulation became non-finite; reduce deformation or integration step')
        rc = self.cfg.r_contact if search_radius is None else search_radius
        n = self.n
        # The initial exclusion criterion is 1.2*r, not r. Its broadphase
        # uses that full radius and local coordinates so a rigid translation
        # cannot change which eligible pairs survive the exact distance test.
        # Keep the historical dynamic candidate-grid policy otherwise.
        grid_pos = pos if search_radius is None else pos - pos.min(axis=0)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            cell_raw = np.floor(grid_pos / rc)
        if (not np.isfinite(rc) or rc <= 0 or not np.isfinite(cell_raw).all()
                or np.any(np.abs(cell_raw) >= 2.**61)):
            raise ValueError('contact candidate grid exceeds the supported integer range')
        cell = cell_raw.astype(np.int64)
        cx = cell[:, 0] - cell[:, 0].min()
        cy = cell[:, 1] - cell[:, 1].min()
        stride = int(cy.max()) + 2
        if (int(cx.max()) + 2) * stride >= 2**63:
            raise ValueError('contact candidate grid exceeds the supported integer range')
        key = cx * stride + cy
        order = np.argsort(key, kind="stable")
        ukey, start = np.unique(key[order], return_index=True)
        count = np.diff(np.append(start, key.size))
        srcs, dsts = [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nk = key + dx * stride + dy
                loc = np.searchsorted(ukey, nk)
                loc_c = np.minimum(loc, ukey.size - 1)
                valid = ukey[loc_c] == nk
                if not valid.any():
                    continue
                s = np.flatnonzero(valid)
                st = start[loc_c[s]]
                ct = count[loc_c[s]]
                total = int(ct.sum())
                if total == 0:
                    continue
                within = np.arange(total) - np.repeat(np.cumsum(ct) - ct, ct)
                srcs.append(np.repeat(s, ct))
                dsts.append(order[np.repeat(st, ct) + within])
        if not srcs:
            return np.zeros((0, 2), dtype=np.int64)
        I = np.concatenate(srcs)
        J = np.concatenate(dsts)
        keep = I < J
        code = I[keep] * np.int64(n) + J[keep]
        code = np.unique(code)
        if self._excl_codes.size:
            code = code[~np.isin(code, self._excl_codes)]
        if fresh and self._rest_codes.size:
            code = code[~np.isin(code, self._rest_codes)]
        return np.stack((code // n, code % n), axis=1).astype(np.int64)

    # ---------------- force / record helpers ----------------
    def _forces(self, pos, cand, step):
        """Spring forces; one bincount scatter instead of six np.add.at calls.

        The index/weight groups are concatenated in the same order the
        previous np.add.at passes used (axial ea, axial eb, bend na, bend nc,
        contact i, contact j), so the per-node floating point summation
        sequence - and therefore the result - is unchanged.
        """
        cfg = self.cfg
        k = cfg.stiffness
        kb = cfg.k_bend_frac * cfg.stiffness
        kc = cfg.k_contact
        rc = cfg.r_contact

        # axial springs
        d = pos[self.eb] - pos[self.ea]
        dx, dy = d[:, 0], d[:, 1]
        L = np.sqrt(dx * dx + dy * dy)
        Ls = np.maximum(L, 1e-12)
        T = k * (L - self.rest) / self.rest
        ax = T * (dx / Ls)
        ay = T * (dy / Ls)
        idx = [self.ea, self.eb]
        wx = [ax, -ax]
        wy = [ay, -ay]

        # bending (next-nearest springs along fibers)
        if cfg.use_bending and len(self.na):
            db = pos[self.nc] - pos[self.na]
            bx0, by0 = db[:, 0], db[:, 1]
            Lb = np.sqrt(bx0 * bx0 + by0 * by0)
            Lbs = np.maximum(Lb, 1e-12)
            Tb = kb * (Lb - self.nnn_rest) / np.maximum(self.nnn_rest, 1e-9)
            bx = Tb * (bx0 / Lbs)
            by = Tb * (by0 / Lbs)
            idx += [self.na, self.nc]
            wx += [bx, -bx]
            wy += [by, -by]

        # contact repulsion
        if cfg.use_contact:
            if (step - 1) % cfg.contact_rebuild == 0:
                cand = self._contact_candidates(pos, fresh=True)
            if len(cand):
                dc = pos[cand[:, 1]] - pos[cand[:, 0]]
                cx0, cy0 = dc[:, 0], dc[:, 1]
                Lc = np.sqrt(cx0 * cx0 + cy0 * cy0)
                mask = (Lc < rc) & (Lc > 1e-9)
                if mask.any():
                    cidx = cand[mask]
                    dcm, Lcm = dc[mask], Lc[mask]
                    Fc = kc * (rc - Lcm)
                    ccx = Fc * (dcm[:, 0] / Lcm)
                    ccy = Fc * (dcm[:, 1] / Lcm)
                    idx += [cidx[:, 0], cidx[:, 1]]
                    wx += [-ccx, ccx]
                    wy += [-ccy, ccy]

        f = np.empty_like(pos)
        # Scatter precisely the force terms enabled for this call. In
        # particular, degree-two triplets must not contribute indices when
        # bending is disabled.
        all_idx = np.concatenate(idx)
        f[:, 0] = np.bincount(all_idx, np.concatenate(wx), self.n)
        f[:, 1] = np.bincount(all_idx, np.concatenate(wy), self.n)
        return f, cand

    def _record(self, pos, cand, Fg, vel, W, rec):
        cfg = self.cfg
        k = cfg.stiffness
        kb = cfg.k_bend_frac * cfg.stiffness
        kc = cfg.k_contact
        rc = cfg.r_contact
        rec["frames"].append(pos.copy())
        dS = pos[self.eb] - pos[self.ea]
        LS = np.linalg.norm(dS, axis=1)
        rec["strains"].append((LS - self.rest) / self.rest)
        rec["spans"].append(pos[self.right, 0].max() - pos[self.left, 0].min())
        rec["e_ax"].append(0.5 * k * (LS - self.rest) ** 2 / self.rest)
        if cfg.use_bending and len(self.na):
            dB = pos[self.nc] - pos[self.na]
            LB = np.linalg.norm(dB, axis=1)
            rec["e_bn"].append(0.5 * kb * (LB - self.nnn_rest) ** 2 /
                               np.maximum(self.nnn_rest, 1e-9))
        else:
            rec["e_bn"].append(np.zeros(0))
        if cfg.use_contact and len(cand):
            dC = pos[cand[:, 1]] - pos[cand[:, 0]]
            LC = np.linalg.norm(dC, axis=1)
            m = LC < rc
            rec["c_pairs"].append(cand[m] if m.any() else
                                  np.zeros((0, 2), dtype=np.int64))
            rec["c_counts"].append(int(m.sum()))
            rec["e_ct"].append(0.5 * kc * (rc - LC[m]) ** 2 if m.any()
                               else np.zeros(0))
        else:
            rec["c_pairs"].append(np.zeros((0, 2), dtype=np.int64))
            rec["c_counts"].append(0)
            rec["e_ct"].append(np.zeros(0))
        rec["forces"].append(Fg)
        rec["e_kin"].append(0.5 * (vel ** 2).sum())
        rec["work"].append(W)

    # ---------------- main loop ----------------
    def run(self, progress_cb=None) -> Engine2Result:
        cfg = self.cfg
        _validate_config(cfg)
        if (cfg.grip_pct, cfg.use_contact, cfg.r_contact) != self._geometry_controls:
            raise ValueError("grip_pct, use_contact or r_contact changed; rebuild the reduced beam solver")
        n = self.n
        pos = self.pos0.copy()
        vel = np.zeros_like(pos)
        Lx = pos[:, 0].max() - pos[:, 0].min()
        target_disp = Lx * (cfg.target_stretch - 1.0)
        decay = np.exp(-cfg.drag * cfg.dt)

        # constrained nodes keep vel == 0 for the whole run, so the
        # integration below can work on full contiguous arrays: the force
        # mask makes the update a no-op there (0 * decay == 0, pos += 0).
        free = np.ones(n, dtype=bool)
        free[self.left] = False
        free[self.right] = False
        free2 = free[:, None]
        fbuf = np.empty_like(pos)
        vbuf = np.empty_like(pos)
        dt = cfg.dt

        rec = {kk: [] for kk in ("frames", "strains", "spans", "forces",
                                 "c_pairs", "c_counts", "e_ax", "e_bn",
                                 "e_ct", "e_kin", "work")}
        W = 0.0
        prev_disp = 0.0
        cand = self._contact_candidates(pos, fresh=True) if cfg.use_contact \
            else np.zeros((0, 2), dtype=np.int64)

        # Keep the force at the current configuration. Reuse it for the next
        # explicit update, then recover the new force after displacement and
        # grip constraints have been applied. Reports and geometry therefore
        # refer to the same state without evaluating every dynamic step twice.
        f, cand = self._forces(pos, cand, 1)
        previous_force = -f[self.right, 0].sum()
        self._record(pos, cand, previous_force, vel, 0.0, rec)

        t0 = time.time()
        total = cfg.num_steps
        if cfg.n_increments > 0:
            # quasi-static continuation: affine predictor per load increment
            # plus short dynamic relaxation. Grip-only dynamics diffuses too
            # slowly across big samples (left end would lag); the predictor
            # keeps the strain field uniform while forces add the non-affine
            # physics (buckling / contact / bending).
            M = int(cfg.n_increments)
            R = max(cfg.num_steps // M, 1)
            total = R * M
            x0min = float(self.pos0[:, 0].min())
            done = 0
            if progress_cb is not None:
                progress_cb(0, total)
            for inc in range(1, M + 1):
                disp = target_disp * (inc / M)
                cur = float(pos[:, 0].max() - x0min)
                if cur > 1e-9:
                    pos[:, 0] = x0min + (pos[:, 0] - x0min) \
                        * ((Lx + disp) / cur)
                    pos[self.left] = self.pos0[self.left]
                for _ in range(R):
                    f, cand = self._forces(pos, cand, done + 1)
                    np.multiply(f, free2, out=fbuf)   # keep f for Fg below
                    fbuf *= dt
                    vel += fbuf
                    vel *= decay
                    np.multiply(vel, dt, out=vbuf)
                    pos += vbuf
                    pos[self.right] = self._right_disp0
                    pos[self.right, 0] += disp
                    done += 1
                # The last relaxation update changed pos; recover the
                # reaction at the configuration that is actually recorded.
                f, cand = self._forces(pos, cand, done + 1)
                Fg = -f[self.right, 0].sum()
                W += 0.5 * (previous_force + Fg) * (disp - prev_disp)
                prev_disp = disp
                previous_force = Fg
                self._record(pos, cand, Fg, vel, W, rec)
                if progress_cb is not None:
                    progress_cb(done, total)
        else:
            if progress_cb is not None:
                progress_cb(0, total)
            ramp = int(cfg.num_steps * cfg.ramp_fraction)
            for step in range(1, cfg.num_steps + 1):
                np.multiply(f, free2, out=fbuf)       # keep f for Fg below
                fbuf *= dt
                vel += fbuf
                vel *= decay
                np.multiply(vel, dt, out=vbuf)
                pos += vbuf
                s = min(step / ramp, 1.0) if ramp > 0 else 1.0
                disp = target_disp * s
                pos[self.right] = self._right_disp0
                pos[self.right, 0] += disp
                f, cand = self._forces(pos, cand, step + 1)
                Fg = -f[self.right, 0].sum()
                W += 0.5 * (previous_force + Fg) * (disp - prev_disp)
                prev_disp = disp
                previous_force = Fg
                if step % cfg.save_interval == 0 or step == cfg.num_steps:
                    self._record(pos, cand, Fg, vel, W, rec)
                    if progress_cb is not None:
                        progress_cb(step, cfg.num_steps)
        frames = np.array(rec["frames"], dtype=np.float32)
        span0 = self.pos0[self.right, 0].max() - self.pos0[self.left, 0].min()
        meta = {"engine": "engine2", "num_steps": total, "requested_num_steps": cfg.num_steps,
                "node_ids": self.node_ids.copy(), "edge_ids": self.edge_ids.copy(),
                "dt": cfg.dt, "target_stretch": cfg.target_stretch,
                "use_bending": cfg.use_bending, "use_contact": cfg.use_contact,
                "n_increments": cfg.n_increments,
                "force_sampling": "recorded_configuration",
                "work_quadrature": "trapezoidal_grip_reaction",
                "wall_seconds": round(time.time() - t0, 2)}
        return Engine2Result(
            frames_xy=frames, edges=self.edges.astype(np.int32),
            edge_rest=self.rest.astype(np.float32),
            edge_strain=np.array(rec["strains"], dtype=np.float32),
            strain_levels=(np.array(rec["spans"]) / span0).astype(np.float32),
            force_curve=np.array(rec["forces"], dtype=np.float32),
            left_nodes=self.left.copy(), right_nodes=self.right.copy(),
            energies={"axial": np.array([float(x.sum()) for x in rec["e_ax"]]),
                      "bend": np.array([float(x.sum()) for x in rec["e_bn"]]),
                      "contact": np.array([float(x.sum()) for x in rec["e_ct"]]),
                      "kinetic": np.array(rec["e_kin"]),
                      "work": np.array(rec["work"])},
            contact_pairs_last=(rec["c_pairs"][-1] if rec["c_pairs"] else
                                np.zeros((0, 2), dtype=np.int64)),
            contact_frames=rec["c_pairs"],
            contact_counts=np.array(rec["c_counts"], dtype=np.int32),
            metadata=meta)


# Public names describe the model without changing the APP's saved class names.
ReducedBeamConfig = Engine2Config
ReducedBeamResult = Engine2Result
ReducedBeamSolver = Engine2
