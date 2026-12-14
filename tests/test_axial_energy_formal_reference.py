"""Numerical bridge for the optional axial-energy proof."""

from fractions import Fraction as F
from math import isqrt, pi
import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._frame_linear_common import _geometry

xy = [(0, 0), (3, 0), (6, 0), (0, 4), (3, 4), (6, 4)]
E = [
    (0, 1),
    (1, 2),
    (3, 4),
    (4, 5),
    (0, 3),
    (1, 4),
    (2, 5),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 4),
]
EA = [5, 8, 3, 4, 9, 7, 3, 7, 2, 6, 9]  # N
ID = [2**53 + 11 + 3 * i for i in [2, 5, 0, 4, 1, 3]]
IDe = [2**53 + 71 + 5 * i for i in [7, 0, 9, 2, 1, 8, 6, 10, 3, 5, 4]]
EA_by_id = dict(zip(IDe, EA))
free = [2, 3, 8, 9]  # x/y of the two central nodes
fix = [i for i in range(2 * len(xy)) if i not in free]
disp = [0, 0, 1, 0, 0, 0, 1, 0]
U = [F(q, 1000) for q in disp]
force = [F(3, 1000), 0, F(-1, 2000), F(4, 1000)]


def _fraction_solve(A, b):
    a = [list(row) + [F(bi)] for row, bi in zip(A, b)]
    n = len(a)
    for j in range(n):
        r = next(k for k in range(j, n) if a[k][j])
        a[j], a[r] = a[r], a[j]
        p = a[j][j]
        a[j] = [x / p for x in a[j]]
        for i in range(n):
            if i != j:
                m = a[i][j]
                a[i] = [x - m * y for x, y in zip(a[i], a[j])]
    return [row[-1] for row in a]


def _exact_reference(keep):
    n = 2 * len(xy)
    M = [[F(0) for _ in range(n)] for _ in range(n)]
    for j in keep:
        a, b = E[j]
        dx = xy[b][0] - xy[a][0]
        dy = xy[b][1] - xy[a][1]
        d = isqrt(dx * dx + dy * dy)
        assert d * d == dx * dx + dy * dy
        v = [-dx, -dy, dx, dy]
        idx = [2 * a, 2 * a + 1, 2 * b, 2 * b + 1]
        for i, p in enumerate(idx):
            for l, q in enumerate(idx):
                M[p][q] += F(EA[j] * v[i] * v[l], d**3)
    G = [[M[i][j] for j in free] for i in free]
    uforce = _fraction_solve(G, force)
    h = [-sum(M[i][j] * v for j, v in zip(fix, U)) for i in free]
    ud = _fraction_solve(G, h)
    uall = [None] * n
    for ids, v in ((free, ud), (fix, U)):
        for i, x in zip(ids, v):
            uall[i] = x
    qd = sum(uall[i] * M[i][j] * uall[j] for i in range(n) for j in range(n)) / 2
    qf = sum(f * x for f, x in zip(force, uforce)) / 2
    return M, uall, uforce, qd, qf


def _production_axial_matrix(keep, reverse, unit):
    factor = {"m": 1.0, "mm": 1e3, "um": 1e6}[unit]
    nodes = [
        dict(id=ID[i], position=[x * factor, y * factor, 0.0])
        for i, (x, y) in enumerate(xy)
    ]
    edges = []
    for j in reversed(keep):
        a, b = E[j]
        a, b = (b, a) if reverse else (a, b)
        edges.append(dict(id=IDe[j], node_i=ID[a], node_j=ID[b], radius=0.025 * factor))
    g = StructureGraph.from_dict(dict(dimension=2, nodes=nodes, edges=edges))
    ni, ei, pos, ij, r, dofs, B, metric = _geometry(g, unit)
    assert ni == sorted(ID) and ei == sorted(IDe[j] for j in keep)
    k = np.zeros((3 * len(ni),) * 2)
    for i, eid in enumerate(ei):
        modulus = EA_by_id[eid] / (pi * r[i] ** 2)
        kij = modulus * metric[i, 0] * np.outer(B[i, 0], B[i, 0])
        k[np.ix_(dofs[i], dofs[i])] += kij
    rows = {node_id: i for i, node_id in enumerate(ni)}
    transl = [rows[node_id] * 3 + d for node_id in ID for d in (0, 1)]
    return k[np.ix_(transl, transl)]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("unit", ["m", "um"])
def test_axial_energy_under_two_controls(unit, reverse):
    base = list(range(len(E)))
    baseline = _exact_reference(base)
    for excluded in ((), (7, 8), (1, 7), (2, 9)):
        keep = [i for i in base if i not in excluded]
        exact_k, exact_u, exact_force_u, exact_ud_energy, exact_f_energy = (
            _exact_reference(keep)
        )
        if excluded:
            assert exact_ud_energy < baseline[3]
            assert exact_f_energy > baseline[4]
        K = _production_axial_matrix(keep, reverse, unit)
        np.testing.assert_allclose(K, np.array(exact_k, float), rtol=3e-15, atol=1e-14)
        Kf = K[np.ix_(free, free)]
        assert np.min(np.linalg.eigvalsh(Kf)) > 1e-8
        u = np.zeros(len(K))
        u[fix] = np.array(U, float)
        u[free] = np.linalg.solve(Kf, -K[np.ix_(free, fix)] @ u[fix])
        f = np.array(force, float)
        force_u = np.linalg.solve(Kf, f)
        np.testing.assert_allclose(u, np.array(exact_u, float), rtol=2e-13, atol=1e-15)
        np.testing.assert_allclose(
            force_u, np.array(exact_force_u, float), rtol=2e-13, atol=1e-15
        )
        np.testing.assert_allclose(
            [0.5 * u @ K @ u, 0.5 * f @ force_u],
            [float(exact_ud_energy), float(exact_f_energy)],
            rtol=2e-13,
            atol=1e-21,
        )


def test_production_geometry_requires_at_least_one_edge():
    with pytest.raises(ValueError, match="requires at least"):
        _production_axial_matrix([], False, "m")
