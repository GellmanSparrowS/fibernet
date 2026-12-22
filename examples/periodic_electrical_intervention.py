"""Screen one or two deletions in a synthetic periodic resistor network.

Conductances and cell are fixed; deleting an edge sets its conductance to zero.
This is not a sensor calibration or a prediction of mechanical damage.
"""

from itertools import combinations
from numbers import Integral
from time import perf_counter

import numpy as np

from fibernet import StructureGraph
from fibernet.sim.linear_transport import solve_periodic_linear_transport


def _case(ends, shifts, weights, points):
    nodes = [2**54 + i for i in range(len(points))]
    edges = [2**55 + i for i in range(len(ends))]
    graph = StructureGraph.from_dict(
        dict(
            dimension=3,
            nodes=[dict(id=i, position=p) for i, p in zip(nodes, points)],
            edges=[
                dict(id=k, node_i=nodes[i], node_j=nodes[j], radius=0.005)
                for k, (i, j) in zip(edges, ends)
            ],
        )
    )
    cell_m = 1e-3 * np.array([[1.0, 0.2, 0.1], [0, 1.3, 0.3], [0, 0, 0.9]])
    return graph, cell_m, dict(zip(edges, shifts)), dict(zip(edges, weights))


def _bridge_case():
    # Two separate winding loops, joined by a nonconducting-in-response bridge.
    return _case(
        [(0, 1), (0, 1), (0, 1), (1, 2), (2, 3), (2, 3)],
        [(0, 0, 0), (0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0)],
        [3.0, 1.0, 2.0, 4.0, 3.0, 6.0],
        [[0.1, 0.2, 0.3], [0.4, 0.2, 0.3], [0.5, 0.4, 0.3], [0.7, 0.5, 0.3]],
    )


def _mesh_case():
    # Two offset circulations, plus seeded chords carrying signed lattice shifts.
    rng = np.random.default_rng(4202)
    n = 24
    ends = [(i, (i + step) % n) for step in (1, 5) for i in range(n)]
    ends += [tuple(map(int, rng.choice(n, size=2, replace=False))) for _ in range(36)]
    steps = rng.choice([-1, 0, 1], (len(ends), 3), p=[0.12, 0.76, 0.12])
    shifts = [tuple(map(int, s)) for s in steps]
    weights = np.exp(rng.uniform(-2, 2, len(ends)))
    return _case(ends, shifts, weights, rng.uniform(0.1, 0.9, (n, 3)).tolist())


class _DeletionScreen:
    """Reference comparison for these fixed synthetic cases, not a library API."""

    def __init__(self, graph, cell_m, shifts, weights, field_V_per_m):
        self.graph, self.cell_m, self.shifts, self.weights = graph, cell_m, shifts, weights
        self.base = self._solve(weights)
        self.ids = self.base.edge_ids
        self.rows = {edge_id: i for i, edge_id in enumerate(self.ids)}
        # The same spatial E is used for every intervention, not d=(1,0,0).
        self.d = cell_m.T @ field_V_per_m
        nodes = {node_id: i for i, node_id in enumerate(sorted(graph.nodes))}
        B = np.zeros((len(self.ids), len(nodes)))
        for k, edge_id in enumerate(self.ids):
            e = graph.edges[edge_id]
            B[k, nodes[e.node_i]], B[k, nodes[e.node_j]] = -1.0, 1.0
        g = np.array([weights[k] for k in self.ids])
        self.Q = None
        # Restrict the shortcut, not the direct solver, to ordinary contrast.
        if len(g) and g.min() > 0 and g.min() / g.max() >= 1e-6 and self.base.winding_rank:
            root_g = np.sqrt(g)
            self.M = root_g[:, None] * B[:, 1:]
            self.condition = np.linalg.cond(self.M)
            if np.isfinite(self.condition) and self.condition < 1e4:
                self.Q, _ = np.linalg.qr(self.M, mode="reduced")
                self.Z = self.base.edge_current_A_per_lattice_V / root_g[:, None]

    def _solve(self, weights):
        return solve_periodic_linear_transport(
            self.graph, self.cell_m, self.shifts, weights, length_unit="m"
        )

    def _deletion_ids(self, deleted):
        deleted = tuple(deleted)
        if not 1 <= len(deleted) <= 2 or any(
            not isinstance(k, Integral) or isinstance(k, (bool, np.bool_)) for k in deleted
        ):
            raise ValueError("select one or two exact integer edge IDs")
        ids = tuple(map(int, deleted))
        if len(set(ids)) != len(ids) or any(k not in self.rows for k in ids):
            raise ValueError("select distinct known edge IDs")
        return ids

    def direct(self, deleted):
        deleted = self._deletion_ids(deleted)
        weights = self.weights.copy()
        weights.update(dict.fromkeys(deleted, 0.0))
        result = self._solve(weights)  # Do not suppress qualification errors.
        return result.lattice_conductance_S, result.winding_rank

    def evaluate(self, deleted):
        """Return lattice C, winding rank and whether a qualified re-solve was needed."""
        deleted = self._deletion_ids(deleted)
        rows = [self.rows[k] for k in deleted]
        if self.Q is not None:
            q = self.Q[rows]
            D = np.eye(len(rows)) - q @ q.T
            least = np.linalg.eigvalsh(D)[0]
            # A disconnected downdate is singular. Also decline unresolved
            # downdates or large estimated condition after the deletion.
            if least > 1e-5 and self.condition / np.sqrt(least) < 1e4:
                t = np.linalg.solve(D, self.Z[rows])
                # Equivalent to C_new = C_old - Z_S.T @ inv(D) @ Z_S.
                # Form the residual Gram instead of subtracting nearly equal powers.
                Z = self.Z + self.Q @ (q.T @ t)
                Z[rows] = 0.0
                rank = self.base.winding_rank
                lattice_s = np.linalg.svd(Z, compute_uv=False)
                spatial_s = np.linalg.svd(Z @ self.cell_m.T, compute_uv=False)
                # Deletion cannot add winding dimensions. A well-separated
                # surviving spectrum is the engineering check for no rank loss.
                # Fall back near the qualified solver's narrower acceptance limits.
                resolved = all(
                    np.isfinite(s).all()
                    and s[rank - 1] > 3e-4 * s[0]
                    and (rank == len(s) or s[rank] < 3e-10 * s[0])
                    for s in (lattice_s, spatial_s)
                )
                residual = np.linalg.norm(self.M.T @ Z)
                scale = np.linalg.norm(self.M) * np.linalg.norm(Z)
                if resolved and residual <= 1e-10 * scale:
                    return Z.T @ Z, rank, False
        C, rank = self.direct(deleted)
        return C, rank, True

    def power(self, C):
        return float(self.d @ C @ self.d)


def main():
    field = np.array([1800.0, -900.0, 1200.0])
    small = _DeletionScreen(*_bridge_case(), field)
    C, rank, fallback = small.evaluate((small.ids[3],))
    print(f"Bridge deleted: rank {rank}, direct fallback {fallback}, {small.power(C):.6g} W")

    start = perf_counter()
    large = _DeletionScreen(*_mesh_case(), field)
    setup = perf_counter() - start
    pairs = list(combinations(large.ids[:16], 2))
    trials = pairs + [(k,) for k in large.ids[:16]]
    start = perf_counter()
    quick = [large.evaluate(edges) for edges in trials]
    screened = perf_counter() - start
    start = perf_counter()
    direct = [large.direct(edges) for edges in trials]
    elapsed = perf_counter() - start
    errors = [
        np.linalg.norm(C - ref) / np.linalg.norm(large.base.lattice_conductance_S)
        for (C, rank, _), (ref, ref_rank) in zip(quick, direct)
        if rank == ref_rank
    ]
    if len(errors) != len(trials) or max(errors) > 1e-9:
        raise RuntimeError("shortcut disagrees with the qualified full solve")
    C0 = large.base.lattice_conductance_S
    measured_loss = [large.power(C0 - C) for C, _, _ in quick]
    q = int(np.argmax(measured_loss[:len(pairs)]))
    i, j = (trials.index((k,)) for k in pairs[q])
    extra = measured_loss[q] - measured_loss[i] - measured_loss[j]
    print(f"Compared {len(trials)} deletions, max relative tensor error {max(errors):.2e}.")
    print(f"Largest screened pair loss {measured_loss[q]:.6g} W; "
          f"beyond summed single losses {extra:.6g} W.")
    print(f"Screen {setup + screened:.4f} s (including setup and guards); direct {elapsed:.4f} s.")


if __name__ == "__main__":
    main()
