"""Replay simultaneous conducting contacts at prescribed fiber poses.

Run from the source checkout: python -m examples.charge_contact_overlap.
The switch uses exact tangency in this synthetic geometry. The prescribed
circuit and final fixed-charge loads do not predict motion or conductance.
"""
import json
from math import log

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._charge_relaxation import advance_passive_charge
from fibernet.sim.electrostatics import GroundedPlanarCollector, evaluate_electrostatic_loads

_RADIUS_M = 3e-6
_INITIAL_CHARGE_C = 3e-13
_INV_CAPACITANCE = 1e15
_TIMES_S = np.array([0., .25, .5, .75, 1.25, 1.5, 1.75, 2.])
# Heights in fiber radii; the two paths have the same initial and final poses.
_HEIGHTS = np.array([(2., 6.), (2., 4.), (2., 4.), (1., 3.),
                     (1., 3.), (1., 6.), (1., 6.), (2., 6.)])


def _replay(heights, *, offset_radii=0., conductive=True, circuit_scale=1.):
    """Advance the charge on each known linear pose interval."""
    inv_cap = _INV_CAPACITANCE / circuit_scale
    plate_S = circuit_scale * log(2.) / _INV_CAPACITANCE
    bridge_S = plate_S / 2.
    edge_gap = max(abs(offset_radii) - 5., 0.)
    charge = np.array([0., _INITIAL_CHARGE_C])
    heat = 0.
    intervals = []
    for start, end, first, second in zip(
        _TIMES_S[:-1], _TIMES_S[1:], heights[:-1], heights[1:]
    ):
        # Vertical gaps are affine and nonnegative for these ordered fibers.
        # Tangency for positive time requires tangency at both interval ends.
        # A nonzero horizontal gap rules out bridge contact for these poses.
        plate = bool(first[0] == second[0] == 1.)
        bridge = bool(edge_gap == 0. and first[1] - first[0] == second[1] - second[0] == 2.)
        g = bridge_S if conductive and bridge else 0.
        charge, dissipated = advance_passive_charge(
            charge, np.eye(2) * inv_cap, [[0., g], [g, 0.]],
            [plate_S if conductive and plate else 0., 0.], end - start,
        )
        intervals.append(dict(start_s=float(start), end_s=float(end),
                              plate_touch=plate, bridge_touch=bridge,
                              charge_C=charge.tolist()))
        heat += dissipated

    graph = StructureGraph(dimension=3, tolerance=1e-12)
    a, b = heights[-1]
    pair_ends = (
        [(-5., 0., a), (5., 0., a)],
        [(offset_radii, -5., b), (offset_radii, 5., b)],
    )
    pairs, ids = [], []
    for endpoints in pair_ends:
        nodes = [graph.add_node(np.array(point) * _RADIUS_M, merge=False)
                 for point in endpoints]
        pairs.append(nodes)
        ids.append(graph.add_edge(*nodes, radius=_RADIUS_M))
    loads = evaluate_electrostatic_loads(
        graph, dict(zip(ids, charge)), dict(zip(ids, range(2))),
        length_unit="m", collector=GroundedPlanarCollector(),
    )
    row_by_id = {key: row for row, key in enumerate(loads.node_ids)}
    fiber_forces = loads.forces_N[[[row_by_id[key] for key in pair]
                                  for pair in pairs]].sum(axis=1)
    return dict(intervals=intervals, charge_C=charge.tolist(), joule_heat_J=heat,
                fiber_force_N=fiber_forces.tolist(),
                ground_leakage_C=float(_INITIAL_CHARGE_C - charge.sum()))


def compare_contact_overlap():
    """Compare forward and reversed contact histories at the same terminal pose."""
    return dict(bridge_first=_replay(_HEIGHTS), plate_first=_replay(_HEIGHTS[::-1]))


if __name__ == "__main__":
    print(json.dumps(compare_contact_overlap(), indent=2, allow_nan=False))
