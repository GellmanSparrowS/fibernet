"""Compare coupled and independent crossing contacts, then conduct heat.

Run: python -m examples.crossing_contact_thermal
Three clamped beams, two prescribed normal contact sites, small deflection,
quasistatic unilateral closure. A four-node thermal reduction retains the
shared beam link. Force-dependent conductance is illustrative, not a pressure,
contact area, adhesion or material calibration. No thermal feedback to mechanics. The output names the order of the two
interfaces and the four temperature locations.
"""

import json
from itertools import product
import numpy as np
from fibernet import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.transient_thermal import solve_transient_thermal
from scipy.linalg import block_diag

_LENGTH_M = 1e-6 * np.array([160.0, 120.0, 150.0])
_SITES_M = 1e-6 * np.array([55.0, 105.0, 48.0, 82.0])
_RADIUS_M = 1e-6 * np.array([1.40, 1.65, 1.55])
_MODULUS_PA = np.array([230e6, 230e6, 230e6])
_GAP_M = np.array([0.070, 0.110]) * 1e-6
_UPPER_DIRECTION = np.array([np.cos(1.21), np.sin(1.21), 0.0])


def _beam_compliance(nseg, mat, Q):
    # Construct three straight skew finite beams; each potential crossing sits at a known interior node.
    m = np.array([0.0, 0.0, 1.0])
    dirs = np.array([[1.0, 0.0, 0.0], _UPPER_DIRECTION, _UPPER_DIRECTION])
    starts = np.array(
        [
            [0.0, 0.0, 0.0],
            np.array([_SITES_M[0], 0.0, _RADIUS_M[0] + _RADIUS_M[1] + _GAP_M[0]])
            - _SITES_M[2] * _UPPER_DIRECTION,
            np.array([_SITES_M[1], 0.0, _RADIUS_M[0] + _RADIUS_M[2] + _GAP_M[1]])
            - _SITES_M[3] * _UPPER_DIRECTION,
        ]
    )
    for j in range(2):
        basis = np.column_stack((dirs[0], -dirs[j + 1], m))
        su = np.linalg.solve(basis, starts[j + 1] - starts[0])
        assert np.allclose(
            su,
            [_SITES_M[j], _SITES_M[j + 2], _RADIUS_M[0] + _RADIUS_M[j + 1] + _GAP_M[j]],
            atol=1e-17,
        )
    blocks = []
    ports = []
    for i, (cut, origin, direction) in enumerate(
        zip(([_SITES_M[0], _SITES_M[1]], [_SITES_M[2]], [_SITES_M[3]]), starts, dirs)
    ):
        bounds = np.r_[0.0, cut, _LENGTH_M[i]]
        t = np.r_[
            np.concatenate(
                [
                    np.linspace(t0, t1, nseg, endpoint=False)
                    for t0, t1 in zip(bounds[:-1], bounds[1:])
                ]
            ),
            _LENGTH_M[i],
        ]
        n = len(t)
        xyz = (origin + t[:, None] * direction) @ Q.T
        edges = np.vstack([np.arange(n - 1), np.arange(1, n)])
        solve = BeamFrameFEM(mat[i], 0.3).solve_3d(
            edges,
            xyz,
            np.full(n - 1, _RADIUS_M[i]),
            forces=np.zeros_like(xyz),
            fixed_nodes=[0, n - 1],
            damping=0.0,
        )
        blocks.append(solve["K"][6:-6, 6:-6].toarray())
        load = np.zeros((n - 2, 6, 2))
        for c in range(len(cut)):
            index = (c + 1) * nseg - 1
            load[index, :3, c if i == 0 else i - 1] = (-1 if i == 0 else 1) * (Q @ m)
        ports.append(load.reshape(-1, 2))
    K = block_diag(*blocks)
    B = np.vstack(ports)
    return B.T @ np.linalg.solve(K, B), K, B


def _contact(C, approach):
    g0 = _GAP_M - approach
    out = []
    for pattern in product((False, True), repeat=2):
        ix = np.flatnonzero(pattern)
        f = np.zeros(2)
        if len(ix):
            f[ix] = np.linalg.solve(C[np.ix_(ix, ix)], -g0[ix])
        g = g0 + C @ f
        if min(g) >= -1e-15 and min(f) >= -1e-18 and np.max(np.abs(g * f)) < 1e-23:
            out.append((g, f))
    if len(out) != 1:
        raise RuntimeError("Expected one feasible contact state at an interior sample")
    return out[0]


def run(reverse=False, *, max_step_s=0.5e-6):
    if not np.isfinite(max_step_s) or max_step_s <= 0:
        raise ValueError("max_step_s must be finite and positive")
    C, _, _ = _beam_compliance(2, _MODULUS_PA, np.eye(3))
    speed = 1e-3
    ratio = C[1, 0] / C[0, 0]
    true = (_GAP_M[1] - ratio * _GAP_M[0]) / (1 - ratio) / speed
    early = _GAP_M[1] / speed
    assert _GAP_M[0] / speed < early < true < 220e-6
    # Union of authoritative events: build subdivisions inside each interval.
    # Do not combine a sampled nominal time with a second copy of an event.
    end_times = (0.0, _GAP_M[0] / speed, early, true)
    nodes = [2**54 + i for i in ((109, 7, 293, 23) if reverse else (7, 23, 109, 293))]
    edges = [2**54 + i for i in ((983, 503, 701) if reverse else (503, 701, 983))]
    positions = [
        [_SITES_M[0], 0.0, 0.0],
        [_SITES_M[1], 0.0, 0.0],
        [_SITES_M[0], 0.0, _RADIUS_M[0] + _RADIUS_M[1] + _GAP_M[0]],
        [_SITES_M[1], 0.0, _RADIUS_M[0] + _RADIUS_M[2] + _GAP_M[1]],
    ]
    pairs = [(0, 1), (0, 2), (1, 3)]
    records = [
        dict(id=e, node_i=nodes[j if reverse else i], node_j=nodes[i if reverse else j])
        for e, (i, j) in zip(edges, pairs)
    ]
    vertices = [dict(id=n, position=p) for n, p in zip(nodes, positions)]
    graph = StructureGraph.from_dict(
        dict(
            dimension=3,
            nodes=vertices[::-1] if reverse else vertices,
            edges=records[::-1] if reverse else records,
        )
    )
    cap = np.array([3.1, 3.1, 2.4, 2.4]) * 1e-10
    initial = np.array([363.15, 363.15, 333.15, 300.15])

    def thermal(H):
        T = initial.copy()
        heat = np.zeros(3)
        for left, right in zip(end_times[:-1], end_times[1:]):
            subdivisions = np.linspace(
                left, right, int(np.ceil((right - left) / max_step_s)) + 1
            )
            for start, stop in zip(subdivisions[:-1], subdivisions[1:]):
                _, force = _contact(H, speed * (start + stop) / 2)
                frac = 0.1 + 0.9 * np.minimum(
                    1.0, np.maximum(0.0, force / 1e-9) ** (2 / 3)
                )
                G = np.r_[0.6e-6, np.array([0.60, 0.55]) * 1e-6 * frac]
                raw = solve_transient_thermal(
                    graph,
                    dict(zip(nodes, cap)),
                    dict(zip(edges, G)),
                    dict(zip(nodes, T)),
                    [0.0, stop - start],
                    length_unit="m",
                )
                ni = {int(n): i for i, n in enumerate(raw.node_ids)}
                ei = {int(e): i for i, e in enumerate(raw.edge_ids)}
                T = raw.temperature_K[-1, [ni[n] for n in nodes]]
                heat += (
                    (stop - start)
                    * raw.edge_heat_rate_W[-1, [ei[e] for e in edges]]
                    * (-1 if reverse else 1)
                )
            expected = np.array(
                [-heat[0] - heat[1], heat[0] - heat[2], heat[1], heat[2]]
            )
            np.testing.assert_allclose(
                cap * (T - initial), expected, rtol=0, atol=2e-18
            )
        return dict(temperature_K=T.tolist(), interface_heat_J=heat[1:].tolist())

    gap, force = _contact(C, speed * (early + true) / 2)
    _, separate = _contact(np.diag(np.diag(C)), speed * (early + true) / 2)
    return dict(
        interface_order=["first_crossing", "second_crossing"],
        temperature_order=[
            "shared_beam_first",
            "shared_beam_second",
            "upper_beam_first",
            "upper_beam_second",
        ],
        second_onset_s=true,
        independent_second_onset_s=early,
        midpoint_gap_m=gap.tolist(),
        midpoint_force_N=force.tolist(),
        independent_midpoint_force_N=separate.tolist(),
        coupled_at_onset=thermal(C),
        independent_at_onset=thermal(np.diag(np.diag(C))),
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
