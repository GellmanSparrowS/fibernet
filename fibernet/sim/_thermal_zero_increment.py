"""Bounded exact verification of lost thermal increments."""
from fractions import Fraction

_MAX_NODES = 8
_MAX_EDGES = 32
_MAX_COMPONENTS = 4


def _f(x):
    return Fraction(float(x))


def _solution_for_component(T, C, Q, dt, g, edges, indices, is_free):
    """Exact free-node backward Euler increment for a small declared component."""
    rows = {i: j for j, i in enumerate(i for i in indices if is_free[i])}
    n = len(rows)
    z = Fraction(0)
    a = [[z for _ in range(n)] for _ in range(n)]
    b = [z for _ in range(n)]
    h = _f(dt)
    for i, j in rows.items():
        a[j][j] = _f(C[i])
        b[j] = h * _f(Q[i])
    for k, i, j in edges:
        if not g[k]:
            continue
        w = h * _f(g[k])
        difference = _f(T[i]) - _f(T[j])
        for u, v, driving in ((i, j, -w * difference), (j, i, w * difference)):
            if u not in rows:
                continue
            r = rows[u]
            a[r][r] += w
            b[r] += driving
            if v in rows:
                a[r][rows[v]] -= w
    # The declared positive capacities and nonnegative conductances give an
    # SPD free-node system, so exact elimination needs no pivoting.
    for j in range(n):
        for i in range(j + 1, n):
            if a[i][j]:
                ratio = a[i][j] / a[j][j]
                for k in range(j + 1, n):
                    a[i][k] -= ratio * a[j][k]
                b[i] -= ratio * b[j]
    for j in range(n - 1, -1, -1):
        b[j] = (b[j] - sum(a[j][k] * b[k] for k in range(j + 1, n))) / a[j][j]
    return {i: b[j] for i, j in rows.items()}


def certify_lost_increments(lost, *, T, C, Q, dt, g, labels, members,
                            component_edges, is_free):
    """Return true only if every lost increment is exactly zero in the model."""
    affected = set(labels[lost])
    if len(affected) > _MAX_COMPONENTS:
        return False
    for component in affected:
        nodes, edges = members[component], component_edges[component]
        if len(nodes) > _MAX_NODES or len(edges) > _MAX_EDGES:
            return False
        solution = _solution_for_component(T, C, Q, dt, g, edges, nodes, is_free)
        if any(solution.get(i) != 0 for i in nodes if lost[i]):
            return False
    return True
