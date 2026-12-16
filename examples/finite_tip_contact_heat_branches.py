"""Bracket first contact at two finite fiber tips and replay a prescribed heat pulse.

Run from the source checkout: python -m examples.finite_tip_contact_heat_branches.

This is a synthetic prescribed trajectory, not a coupled deposition or bonding model.
The pointwise center-position error uses the same clock for the full path.
The contact intervals provide sufficient ordering conditions, not probabilities.
The plate is later than the compared tip contacts in this fixture. Each retained
branch replays an independently prescribed pulse on a lumped thermal graph.
"""

import json
import math
import numpy as np
from scipy.optimize import brentq

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.transient_thermal import solve_transient_thermal


def earliest(p, q, a, b, R):
    """Convex squared distance on a linear sweep against a closed finite segment."""
    p, q, a, b = map(lambda x: np.asarray(x, dtype=float), (p, q, a, b))
    v = q - p
    d = b - a
    m = float(d @ d)
    if not m:
        raise ValueError("degenerate fiber")
    u0 = (p - a) @ d / m
    u1 = v @ d / m
    cuts = sorted(
        [0.0, 1.0] + [s for k in (0.0, 1.0) if u1 and 0 < (s := (k - u0) / u1) < 1]
    )
    for i, j in zip(cuts, cuts[1:]):
        center = u0 + u1 * (i + j) / 2
        cap = min(1.0, max(0.0, center))
        if 0 < center < 1:
            w = p - a - u0 * d
            u = v - u1 * d
        else:
            w = p - a - cap * d
            u = v

        def g(s):
            x = w + s * u
            return float(x @ x - R * R)

        if g(i) <= 0:
            return i
        vel = u @ u
        if not vel:
            continue
        k = float(np.clip(-w @ u / vel, i, j))
        if g(k) <= 0:
            return brentq(g, i, k, xtol=1e-14) if g(k) < 0 else k
    return None


def path_hit(path, a, b, r):
    for (t, p), (u, q) in zip(path, path[1:]):
        w = earliest(p, q, a, b, r)
        if w is not None:
            return t + w * (u - t)
    return math.inf


def experiment(delta, dy=0):
    path = [
        (0, [-40, dy, 55]),
        (0.25, [-30, dy, 38]),
        (0.75, [10, dy, 38]),
        (1, [10, dy, 3]),
        (1.01, [10, dy, 1.6]),
    ]
    sides = {
        2**53 + 1: ([0, -24, 35], [0, -4, 35]),
        2**53 + 3: ([delta, 4, 35], [delta, 24, 35]),
    }
    return path, sides


ids = (2**53 + 43, 2**53 + 1, 2**53 + 3)
links = (2**53 + 85, 2**53 + 81)
graph = StructureGraph.from_dict(
    {
        "dimension": 3,
        "tolerance": 1e-12,
        "nodes": [
            {"id": i, "position": x}
            for i, x in zip(ids, ((0, 0, 0), (1e-5, 0, 0), (0, 1e-5, 0)))
        ],
        "edges": [
            {"id": e, "node_i": ids[0], "node_j": j, "radius": 1e-6}
            for e, j in zip(links, ids[1:])
        ],
    }
)
capacity = 2e-11
conductance = 8e-7
duration = 20e-6
initial = (351.0, 304.0, 338.0)


def _replay(active):
    rr = solve_transient_thermal(
        graph,
        dict.fromkeys(ids, capacity),
        {l: conductance * (l == active) for l in links},
        dict(zip(ids, initial)),
        np.linspace(0, duration, 401),
        length_unit="m",
    )
    ix = [list(rr.node_ids).index(i) for i in ids]
    end = rr.temperature_K[-1, ix]
    q = capacity * (end - np.asarray(initial))
    return q


def _classify(bounds):
    possible = [
        i
        for i, (earliest, _) in bounds.items()
        if math.isfinite(earliest)
        and earliest
        <= min((v[1] for j, v in bounds.items() if j != i), default=math.inf)
    ]
    resolved = [
        i
        for i in possible
        if math.isfinite(bounds[i][1])
        and bounds[i][1]
        < min((v[0] for j, v in bounds.items() if j != i), default=math.inf)
    ]
    return (
        "resolved" if resolved else "unresolved" if possible else "no_contact",
        possible,
    )


def run_example():
    rows = []
    for delta in (0.4, 1.5):
        trajectory, sides = experiment(delta)
        bounds = {
            i: (path_hit(trajectory, *s, 6.25), path_hit(trajectory, *s, 5.75))
            for i, s in sides.items()
        }
        status, allowed = _classify(bounds)
        rows.append(
            {
                "receiver_offset_um": delta,
                "trajectory_error_bound_um": 0.25,
                "first_contact": status,
                "pulse_duration_s": duration,
                "first_time_bounds_fraction": {
                    str(i): [x if math.isfinite(x) else None for x in v]
                    for i, v in bounds.items()
                },
                "conditional_net_heat_J": {
                    str(i): dict(
                        zip(map(str, ids), _replay(links[ids.index(i) - 1]).tolist())
                    )
                    for i in allowed
                },
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(run_example(), allow_nan=False, sort_keys=True))
