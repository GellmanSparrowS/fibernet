# SPDX-License-Identifier: MIT
"""Fixed-charge electrostatic loads for straight 3D fiber segments."""

from dataclasses import dataclass
from typing import Mapping, Optional, Union

import numpy as np

from fibernet.core.structure_graph import StructureGraph

__all__ = [
    "ElectrostaticLoads",
    "GroundedPlanarCollector",
    "PrescribedChargeSheet",
    "evaluate_electrostatic_loads",
]


@dataclass(frozen=True)
class ElectrostaticLoads:
    """Nodal loads and interaction energy; arrays returned by the evaluator are read-only."""

    node_ids: tuple[int, ...]
    forces_N: np.ndarray
    potential_J: float
    collector_reaction_N: np.ndarray


@dataclass(frozen=True)
class PrescribedChargeSheet:
    """Uniform surface charge on a finite XY rectangle centered at the origin."""

    half_width_m: float
    half_length_m: float
    surface_charge_C_per_m2: float


@dataclass(frozen=True)
class GroundedPlanarCollector:
    """An infinite grounded conductor, optionally below a planar dielectric.

    The top surface is at z = 0. Zero thickness means bare metal.
    """

    dielectric_thickness_m: float = 0.0
    dielectric_relative_permittivity: float = 1.0


def evaluate_electrostatic_loads(
    graph: StructureGraph,
    edge_charge_C: Mapping[int, float],
    fiber_id_by_edge: Mapping[int, int],
    *,
    length_unit: str,
    collector: Optional[Union[PrescribedChargeSheet, GroundedPlanarCollector]] = None,
    ambient_relative_permittivity: float = 1.0,
) -> ElectrostaticLoads:
    """Evaluate a fixed-charge snapshot without modifying the input graph.

    Both mappings use the same stable edge IDs. The values in edge_charge_C
    are total coulombs on each straight edge, not a line density. Edges from
    the same parent fiber omit direct interactions; their collector-induced
    terms remain. length_unit describes the graph, not the collector inputs.

    The result gives newtons in stable node-ID order and interaction energy in
    joules. It excludes isolated self energy and does not solve capacitance,
    charge transfer, contact, or deposition. Reevaluate at each new geometry
    when coupling these loads to a mechanical solver.
    """
    sheet = slab = None
    if isinstance(collector, PrescribedChargeSheet):
        sheet = (collector.half_width_m, collector.half_length_m,
                 collector.surface_charge_C_per_m2)
    elif isinstance(collector, GroundedPlanarCollector):
        slab = (collector.dielectric_thickness_m,
                collector.dielectric_relative_permittivity)
    elif collector is not None:
        raise TypeError("collector must be a PrescribedChargeSheet or GroundedPlanarCollector")

    from fibernet.sim._electrostatic_loads import electrostatic_loads

    return electrostatic_loads(
        graph, edge_charge_C, fiber_id_by_edge,
        length_unit=length_unit, sheet=sheet, grounded_slab=slab,
        eps_r=ambient_relative_permittivity,
    )
