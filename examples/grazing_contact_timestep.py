"""Resolve a brief sphere–fiber interaction by refining the time step.

Run from the source checkout: python -m examples.grazing_contact_timestep
The connected fixture and material values are synthetic. The geometric
reference follows a prescribed straight path against the initial fibers;
the solver instead advances the free sphere. A bounded replay of the native
drift frames witnesses hidden events or reports unresolved cases. It does
not change the solver, predict an impact time, or decide capture.
"""

import json
import math

import numpy as np

from examples.finite_tip_contact_heat_branches import earliest
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion

_TIME_S = .001
_SPHERE_RADIUS_M = .00092
_FIBER_RADIUS_M = .000075
_REACH_M = .0004


def _fixture():
    nodes = []
    rings = []
    for k, radius in enumerate((.00055, .00115, .00220)):
        ring = []
        for j in range(8):
            a = j * math.pi / 4
            nid = 2**53 + 33 + k * 8 + j
            nodes.append({"id": nid, "position": (
                radius * math.cos(a), radius * math.sin(a),
                (3 - k) * 4e-5 * math.sin(2 * a + .21 * k),
            )})
            ring.append(nid)
        rings.append(ring)
    graph = StructureGraph.from_dict({"dimension": 3, "tolerance": 1e-12, "nodes": nodes})
    for ring in rings:
        ids = [graph.add_edge(ring[j], ring[(j + 1) % 8], radius=_FIBER_RADIUS_M)
               for j in range(8)]
    for inner, outer in zip(rings, rings[1:]):
        for j in range(8):
            graph.add_edge(inner[j], outer[j], radius=_FIBER_RADIUS_M)
            if j % 2 == 0:
                graph.add_edge(inner[j], outer[(j + 1) % 8], radius=_FIBER_RADIUS_M)
    return graph, tuple(rings[-1]), ids[0]


_DRIFT_EPS_M = 4e-13


def _swept_box_distance(first, last):
    low = np.minimum(first.min(axis=-2), last.min(axis=-2))
    high = np.maximum(first.max(axis=-2), last.max(axis=-2))
    return np.linalg.norm(np.maximum(np.maximum(low, -high), 0.), axis=-1)


def _drift_gap_probe(first, last, cutoff, budget=384):
    """Classify a finite moving segment relative to a fixed sphere centre.

    Both endpoint poses must be outside support. Positions interpolate
    linearly during the native drift. Returns a measured in-support sample,
    exclusion, or uncertainty; a witnessed sample is not first-touch time.
    """
    margin = _DRIFT_EPS_M  # numerical margin, not an added physical range
    if _swept_box_distance(first, last) > cutoff + margin:
        return "clear", None
    diff = last - first
    speed = float(np.max(np.linalg.norm(diff, axis=1)))

    def gap_at(t):
        a, b = first + t * diff
        edge = b - a
        norm_sq = float(edge @ edge)
        # A zero-length interpolated edge has a point distance.
        s = float(np.clip(-(a @ edge) / norm_sq, 0., 1.)) if norm_sq else 0.
        return float(np.linalg.norm(a + s * edge) - cutoff)

    g0, g1 = gap_at(0.), gap_at(1.)
    if min(g0, g1) < -margin:
        return "visible", None
    if min(g0, g1) <= margin:
        return "unresolved", None
    if .5 * (g0 + g1 - speed) > margin:
        return "clear", None

    # A verified sample at a material point's closest-approach time is
    # a witness, but failure to find one does not certify exclusion.
    origin = first.mean(axis=0)
    delta = diff.mean(axis=0)
    speed_sq = float(delta @ delta)
    if speed_sq:
        t = float(np.clip(-(origin @ delta) / speed_sq, 0., 1.))
        g = gap_at(t)
        if g < -margin:
            return "witness", (t, g)

    deferred = [(0., 1.)]
    unresolved = False
    for _ in range(budget):
        if not deferred:
            break
        lo, hi = deferred.pop()
        t = .5 * (lo + hi)
        g = gap_at(t)
        if g < -margin:
            return "witness", (t, g)
        travel = speed * (hi - lo) / 2
        if g - travel > margin:
            continue
        if travel <= margin or hi - lo <= 2.**-18:
            unresolved = True
        else:
            deferred.extend(((t, hi), (lo, t)))
    return ("unresolved" if unresolved or deferred else "clear"), None


def _drift_events(graph, result, cutoff):
    """Replay consecutive native drift frames without modifying the simulation."""
    row = {node: i for i, node in enumerate(result.node_ids)}
    edge_ids = tuple(graph.edges)
    edges = np.asarray([(row[e.node_i], row[e.node_j]) for e in graph.edges.values()])
    if not np.array_equal(result.saved_steps, np.arange(len(result.sphere_centers_m))):
        raise ValueError("drift replay requires every simulation frame")
    xyz = result.fiber_positions_m - result.sphere_centers_m[:, None, :]
    witnessed, unresolved = [], []
    for step, (p0, p1) in enumerate(zip(xyz[:-1], xyz[1:])):
        first, last = p0[edges], p1[edges]
        box_distance = _swept_box_distance(first, last)
        for i in np.flatnonzero(box_distance <= cutoff + _DRIFT_EPS_M):
            mode, sample = _drift_gap_probe(first[i], last[i], cutoff)
            if mode == "witness":
                fraction, gap = sample
                witnessed.append({"edge_id": str(edge_ids[i]), "step": step,
                                   "witness_time_s": (step + fraction) * result.time_step_s,
                                   "witness_gap_m": gap})
            elif mode == "unresolved":
                unresolved.append({"edge_id": str(edge_ids[i]), "step": step})
    return witnessed, unresolved



def _case(graph, fixed, edge_id, work, outside):
    edge = graph.edges[edge_id]
    a, b = (np.asarray(graph.nodes[i].position) for i in (edge.node_i, edge.node_j))
    axis = (b - a) / np.linalg.norm(b - a)
    lateral = np.cross([0., 0., 1.], axis)
    lateral /= np.linalg.norm(lateral)
    normal = np.cross(axis, lateral)
    bare = _SPHERE_RADIUS_M + _FIBER_RADIUS_M
    cutoff = bare + (_REACH_M if work else 0.)
    scale = _REACH_M if work else bare
    offset = (.002 if outside else -.002) * scale**2 / cutoff
    span = .09 * scale
    center = (a + b) / 2 + (cutoff + offset) * normal
    start, end = center - span * lateral, center + span * lateral
    crossings = []
    for eid, other in graph.edges.items():
        p, q = (graph.nodes[i].position for i in (other.node_i, other.node_j))
        entry = earliest(start, end, p, q, cutoff)
        if entry is not None:
            crossings.append({"edge_id": str(eid), "entry_time_s": entry * _TIME_S})
    runs = []
    for steps in (1, 16, 64):
        dt = _TIME_S / steps
        result = simulate_fiber_sphere_adhesion(
            graph, fixed_node_ids=fixed, nodal_masses_kg=dict.fromkeys(graph.nodes, .1),
            axial_EA_N=.025, sphere_mass_kg=.001, sphere_radius_m=_SPHERE_RADIUS_M,
            sphere_center_m=start, sphere_velocity_m_per_s=(end - start) / _TIME_S,
            contact_kappa_N_per_m2=210., work_per_length_J_per_m=work,
            interaction_range_m=_REACH_M, time_step_s=dt, steps=steps, save_every=1,
            contact_integration="reference", record_cohesive_force=True,
        )
        force = result.sphere_cohesive_force_N if work else result.sphere_contact_force_N
        signed = force @ normal
        witnessed, unresolved = _drift_events(graph, result, cutoff)
        runs.append({
            "steps": steps,
            "peak_force_N": float(np.max(np.linalg.norm(force, axis=1))),
            "normal_impulse_N_s": float(.5 * dt * np.sum(signed[:-1] + signed[1:])),
            "sampled_outside_witnesses": witnessed,
            "unresolved_drifts": unresolved,
        })
    return {"near_miss": outside, "work_per_length_J_per_m": work,
            "force_component": "cohesive" if work else "contact",
            "prescribed_path_entries": crossings, "runs": runs}


def run_example():
    """Compare fixed-horizon resolutions and two nonzero cohesive strengths."""
    graph, fixed, edge_id = _fixture()
    return {"node_count": len(graph.nodes), "edge_count": len(graph.edges),
            "target_edge_id": str(edge_id),
            "cases": [_case(graph, fixed, edge_id, work, outside)
                      for work in (0., 1e-6, 3e-6) for outside in (False, True)]}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
