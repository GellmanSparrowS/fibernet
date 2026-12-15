# SPDX-License-Identifier: MIT
"""Compare fixed-charge touch order and the corresponding heat paths.

Run from a source checkout: python -m examples.charged_fiber_first_touch
An ideal grounded plate and two supported fibers form an illustrative fixture.
The beam solve is one-way at each imposed height, with straight deformed
segments used to screen touch order. Thermal dwell and conductance are
prescribed; the example does not solve deposition dynamics or adhesion.
"""

import json
from functools import lru_cache
from numbers import Integral

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from fibernet.core.structure_graph import StructureGraph
from fibernet.examples.fixed_charge_beam import _solve
from fibernet.sim.electrostatics import GroundedPlanarCollector, evaluate_electrostatic_loads
from fibernet.sim.transient_thermal import solve_transient_thermal


R = 0.75
RECEIVER = R + 0.03
base = 2**54 + 100


def _graph(h, n, mirror):
    x = np.linspace(-1.0, 1.0, n + 1)
    z = np.full(n + 1, RECEIVER)
    p = (
        np.vstack(
            (np.c_[75 * x, 0 * x, z], np.c_[70 * x, mirror * (2 * R + 0.10 * abs(x)), 0 * x + h])
        )
        * 1e-6
    )
    ids = [base + 7 * i for i in range(2 * n + 2)]
    ed = [base + 300 + 11 * i for i in range(2 * n)]
    pairs = [(s + i, s + i + 1) for s in (0, n + 1) for i in range(n)]
    g = StructureGraph.from_dict(
        dict(
            dimension=3,
            tolerance=1e-12,
            nodes=[dict(id=k, position=list(x)) for k, x in zip(ids, p)],
            edges=[
                dict(id=e, node_i=ids[i], node_j=ids[j], radius=R * 1e-6)
                for e, (i, j) in zip(ed, pairs)
            ],
        )
    )
    return g, p, ids, ed


def _gaps_um(p, n):
    w = p[n + 1 :, 1:] * 1e6
    z = w - np.array([0, RECEIVER])
    dif = np.diff(z, axis=0)
    q = np.einsum("ij,ij->i", dif, dif)
    a = np.clip(-np.einsum("ij,ij->i", z[:-1], dif) / np.where(q == 0, 1, q), 0, 1)
    dn = min(np.linalg.norm(z[:-1] + a[:, None] * dif, axis=1))
    if np.max(np.abs(p[n + 1 :, 0])) >= 75e-6:
        raise RuntimeError("receiver endpoint proximity is not covered")
    return np.min(w[:, 1]) - R, dn - 2 * R


def _first_touch(sign, segment_count, mirror):
    n = segment_count
    collector = GroundedPlanarCollector()

    @lru_cache(None)
    def eval_at(h):
        g, p, nodes, edges = _graph(h, n, mirror)
        q = {
            e: ((2e-15 / n) * (1 if i < n else sign) if sign else 0.0) for i, e in enumerate(edges)
        }
        owners = {e: base + 1000 + (i // n) for i, e in enumerate(edges)}
        clamp = nodes[: n + 1] + [nodes[n + 1], nodes[-1]]
        load = evaluate_electrostatic_loads(g, q, owners, length_unit="m", collector=collector)
        u, f, m = _solve(g, load, clamp, young=300e6)
        if not (f < 1e-18 and m < 1e-22):
            raise RuntimeError("beam force or moment balance failed")
        last = np.stack([u[n] for n in nodes])
        if np.max(np.abs(last)) >= 0.3e-6:
            raise RuntimeError("outside the small-displacement fixture")
        return _gaps_um(p + last, n), list(last[n + 1 + n // 2] * 1e9)

    hi = 2.0
    lo = R + 5e-5
    h_plate = (
        brentq(lambda h: eval_at(h)[0][0], lo, hi, xtol=0.000025) if eval_at(lo)[0][0] < 0 else lo
    )
    g, um = eval_at(h_plate)
    # This companion gap at the unconstrained plate candidate is a
    # classification test, not a post-impact trajectory.
    # Do not select a thermal path when the competing gap is within 5 nm.
    category = "unresolved" if abs(g[1]) <= 0.005 else ("fiber" if g[1] < 0 else "plate")
    if category == "fiber":
        a, b = h_plate, hi
        touch = brentq(lambda h: eval_at(h)[0][1], a, b, xtol=0.000025)
        if eval_at(touch)[0][0] <= 0:
            raise RuntimeError("touch candidates overlap")
    else:
        touch = h_plate if category == "plate" and h_plate > lo else None
    sampled_heights = np.linspace(max(h_plate, touch or h_plate), hi, 9)[1:]
    if min(min(eval_at(float(h))[0]) for h in sampled_heights) <= 0:
        raise RuntimeError("earlier sampled contact prevents this classification")
    return dict(
        plate_candidate_um=h_plate,
        fiber_gap_at_plate_nm=1000 * g[1],
        classification=category,
        higher_touch_um=touch,
        midpoint_displacement_nm=um,
    )


def _thermal_replay(h, kind, segment_count, mirror, steps):
    n = segment_count
    nodes = [base + 7 * i for i in range(2 * n + 2)] + [base + 2000, base + 2007]
    p_a, p_b = nodes[n // 2], nodes[n + 1 + n // 2]
    skin, bulk = nodes[-2:]
    members = [(nodes[s + i], nodes[s + i + 1]) for s in (0, n + 1) for i in range(n)]
    members.extend([(p_a, skin), (p_b, p_a), (p_b, skin), (skin, bulk)])
    edges = [base + 300 + 11 * i for i in range(len(members))]
    ix = {k: i for i, k in enumerate(nodes)}
    x = np.linspace(-1, 1, n + 1)
    coord = (
        np.vstack(
            (
                np.c_[75 * x, 0 * x, 0 * x + 0.78],
                np.c_[70 * x, mirror * (1.5 + 0.10 * abs(x)), 0 * x + h],
                [0, 1.5 * mirror, 0],
                [0, 1.5 * mirror, -5],
            )
        )
        * 1e-6
    )
    g = StructureGraph.from_dict(
        dict(
            dimension=3,
            tolerance=1e-12,
            nodes=[dict(id=k, position=p.tolist()) for k, p in zip(nodes, coord)],
            edges=[
                dict(id=e, node_i=i, node_j=j, radius=0.75e-6) for e, (i, j) in zip(edges, members)
            ],
        )
    )
    # Keep total fiber heat capacity and end-to-end axial conductance fixed.
    cv = np.array([0.5] + [1.0] * (n - 1) + [0.5]) * (4.0 / n)
    c = np.r_[cv, cv, 2.0, 8.0] * 1e-11
    initial = np.array([304.0] * (n + 1) + [351.0] * (n + 1) + [304.0] * 2)
    duration = 20e-6
    current = initial.copy()
    off = np.array([0.5e-6 * n] * (2 * n) + [0.4e-6, 0.0, 0.0, 5e-6])
    g_start = off.copy()
    g_start[2 * n + (1 if kind == "fiber" else 2)] = 0.8e-6
    D = []
    ref = initial.copy()
    for phase, k in [("dwell", g_start), ("open", off)]:
        t = np.linspace(0, duration, steps + 1)
        r = solve_transient_thermal(
            g,
            dict(zip(nodes, c)),
            dict(zip(edges, k)),
            dict(zip(nodes, current)),
            t,
            length_unit="m",
        )
        M = np.zeros((len(nodes), len(nodes)))
        for (u, v), kk in zip(members, k):
            i, j = ix[u], ix[v]
            M[i, i] -= kk / c[i]
            M[i, j] += kk / c[i]
            M[j, i] += kk / c[j]
            M[j, j] -= kk / c[j]
        ref = expm(duration * M) @ ref
        nc = {key: i for i, key in enumerate(r.node_ids)}
        ec = {key: i for i, key in enumerate(r.edge_ids)}
        current = r.temperature_K[-1, [nc[key] for key in nodes]]
        heat = (
            np.diff(r.times_s) @ r.edge_heat_rate_W[1:, [ec[e] for e in edges[2 * n : 2 * n + 3]]]
        )
        defect = float(c @ (current - initial))
        if abs(defect) >= 1e-19:
            raise RuntimeError("isolated thermal energy did not balance")
        D.append(
            dict(
                phase=phase,
                receiver_to_collector_J=float(heat[0]),
                incoming_to_fiber_J=float(heat[1]),
                incoming_to_collector_J=float(heat[2]),
                energy_defect_J=defect,
                error_K=float(max(abs(current - ref))),
                plate_K=float(current[-2]),
            )
        )
    return D


def run_example(segment_count=4, mirror=1, thermal_steps=320):
    """Compare charge sign at one near-grazing geometry without selecting a neutral path."""
    if any(
        not isinstance(v, Integral) or isinstance(v, bool)
        for v in (segment_count, mirror, thermal_steps)
    ):
        raise TypeError("reference options must be integers")
    if segment_count not in (2, 4, 8) or mirror not in (-1, 1) or thermal_steps not in (160, 320):
        raise ValueError("unsupported reference resolution or orientation")
    cases = {}
    for label, sign in (("opposite", -1), ("uncharged", 0), ("same", 1)):
        result = _first_touch(sign, segment_count, mirror)
        kind = result["classification"]
        height = result["higher_touch_um"]
        result["thermal"] = (
            None
            if height is None
            else _thermal_replay(height, kind, segment_count, mirror, thermal_steps)
        )
        cases[label] = result
    return cases


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
