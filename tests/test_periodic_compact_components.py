"""Exact compact periodic graph discovery across mixed conducting components."""
from collections import deque

import numpy as np
import pytest

from fibernet import StructureGraph
from fibernet.sim.linear_transport import (
    _periodic_compact_components,
    _periodic_winding_rank,
    solve_periodic_linear_transport,
)


def _reference_bfs(n, ends, shifts, positive):
    adj = [[] for _ in range(n)]
    for k, (a, b) in enumerate(ends):
        if positive[k]:
            adj[a].append((b, k, 1))
            adj[b].append((a, k, -1))
    seen = {}
    for i in range(n):
        if i in seen:
            continue
        seen[i] = (0, 0, 0)
        q = deque([i])
        nodes, edges, tree = {i}, set(), []
        while q:
            a = q.popleft()
            for b, k, d in adj[a]:
                edges.add(k)
                if b not in seen:
                    seen[b] = tuple(x + d * int(y) for x, y in zip(seen[a], shifts[k]))
                    nodes.add(b)
                    q.append(b)
                    tree.append((b, a, k, d))
        ee = sorted(edges)
        if not ee:
            continue
        cycles = [
            tuple(int(x) + y - z for x, y, z in zip(shifts[k], seen[ends[k, 0]], seen[ends[k, 1]]))
            for k in ee
        ]
        yield i, np.asarray(sorted(nodes)), np.asarray(ee), np.asarray(tree).reshape(-1, 4), np.asarray(cycles).reshape(-1, 3)


@pytest.mark.parametrize("seed", range(12))
def test_compact_discovery_keeps_exact_root_tree_and_cycles(seed):
    rng = np.random.default_rng(seed)
    n = 80
    ends = rng.integers(0, n - 8, (240, 2), dtype=np.int64)
    shifts = rng.integers(-(2**31 - 1), 2**31 - 1, (len(ends), 3), dtype=np.int64)
    positive = rng.random(len(ends)) > 0.45
    old = list(_reference_bfs(n, ends, shifts, positive))
    new = list(_periodic_compact_components(n, ends, shifts, positive))
    assert len(old) == len(new)
    for a, b in zip(old, new):
        assert a[0] == b[0]
        for x, y in zip(a[1:], b[1:]):
            np.testing.assert_array_equal(x, y)


def _mixed_graph(n):
    base = 2**63 - 10000000
    ids = [base + 3 * i for i in range(n)]
    ends = [(0, 1), (1, 0), (2, 3), (3, 2)]
    shifts = [(0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 1, 0)]
    g = [2., 3., 4., 5.]
    for i in range(4, 133):
        ends.append((i, 4 + (i - 3) % 129))
        shifts.append((0, 0, 15 * int(i == 132)))
        g.append(3. + ((i * 7) % 9) / 10)
    ends.extend([(0, 4), (1, 2)])
    shifts.extend([(2**31 - 1, 0, 0), (0, 0, 1)])
    g.extend([0., 0.])
    edge_ids = [base + 3000000 + k * 5 for k in range(len(ends))]
    graph = StructureGraph.from_dict(dict(
        dimension=3,
        nodes=[dict(id=ids[i], position=[float(i % 17), float(i // 17), float(i % 7)]) for i in range(n - 1, -1, -1)],
        edges=[dict(id=e, node_i=ids[a], node_j=ids[b], radius=.01) for e, (a, b) in zip(edge_ids, ends)],
    ))
    result = solve_periodic_linear_transport(
        graph, np.eye(3), dict(zip(edge_ids, shifts)), dict(zip(edge_ids, g)), length_unit="m",
    )
    expected = np.diag([1 / (1/2 + 1/3), 1 / (1/4 + 1/5), 225 / sum(1/x for x in g[4:133])])
    return result, expected


def test_large_mixed_components_match_same_unpadded_graph_and_analytic_result():
    small, expected = _mixed_graph(133)
    large, _ = _mixed_graph(8001)
    assert small.edge_ids == large.edge_ids
    assert small.winding_rank == large.winding_rank == 3
    for key in ("lattice_conductance_S", "conductivity_S_per_m", "edge_current_A_per_lattice_V"):
        a, b = getattr(small, key), getattr(large, key)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
        assert not a.flags.writeable and not b.flags.writeable
    np.testing.assert_allclose(large.lattice_conductance_S, expected, rtol=1e-9, atol=1e-10)


def test_winding_rank_uses_exact_integer_cross_products():
    n = 2**50
    assert _periodic_winding_rank(np.array([[n, n-1, 0], [n+1, n, 0]], dtype=np.int64)) == 2
    assert _periodic_winding_rank(np.array([[n, n-1, 0], [n+1, n, 0], [0, 0, 1]], dtype=np.int64)) == 3
    assert _periodic_winding_rank(np.array([[n, n, 0], [n-1, n-1, 0]], dtype=np.int64)) == 1
