# SPDX-License-Identifier: MIT
"""Fixed-charge electrostatic loads for straight 3D fiber segments."""

from dataclasses import dataclass
from typing import Mapping, Optional, Union, Protocol

import numpy as np

from fibernet.core.structure_graph import StructureGraph

__all__ = [
    "ElectrostaticLoads",
    "ElectrostaticApproximationDiagnostics",
    "GroundedPlanarCollector",
    "PrescribedChargeSheet",
    "evaluate_electrostatic_loads",
    "prepare_electrostatic_loads",
    "PreparedElectrostaticLoads",
]


@dataclass(frozen=True)
class ElectrostaticApproximationDiagnostics:
    """Work counts and bound on energy error from far-field approximation.

    Not a pointwise force bound or quadrature roundoff bound.
    """
    opening_angle: float
    exact_line_pairs: int
    adaptive_line_pairs: int
    approximate_line_pairs: int
    far_cluster_pairs: int
    far_field_energy_error_bound_J: float
    collector_adaptive_segments: int = 0
    collector_quadrature_segments: int = 0


@dataclass(frozen=True)
class ElectrostaticLoads:
    """Nodal loads and interaction energy; arrays returned by the evaluator are read-only."""

    node_ids: tuple[int, ...]
    forces_N: np.ndarray
    potential_J: float
    collector_reaction_N: np.ndarray

    @property
    def approximation(self) -> Optional[ElectrostaticApproximationDiagnostics]:
        """None for the existing exact evaluator."""
        return None


@dataclass(frozen=True)
class _ApproximateElectrostaticLoads(ElectrostaticLoads):
    _approximation: ElectrostaticApproximationDiagnostics

    @property
    def approximation(self) -> ElectrostaticApproximationDiagnostics:
        return self._approximation


class PreparedElectrostaticLoads(Protocol):
    """Caller-owned electrostatic plan interface for stable graph geometry."""

    @property
    def node_ids(self) -> tuple[int, ...]: ...

    def evaluate(self, graph: StructureGraph) -> ElectrostaticLoads: ...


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
    approximation_opening_angle: Optional[float] = None,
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

    By default the original direct line integral is used. An explicit
    approximation_opening_angle in [0.1, 0.45] selects a bounded-work,
    pair-symmetric quadrupole tree for free space, prescribed charge sheet
    or a bare grounded collector. This is an approximation, not an exact force tolerance;
    the returned diagnostics give a conservative energy-error bound.
    Geometry may require rebuilding the tree at each snapshot.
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
        approximation_opening_angle=approximation_opening_angle,
    )

def prepare_electrostatic_loads(
    graph: StructureGraph,
    edge_charge_C: Mapping[int, float],
    fiber_id_by_edge: Mapping[int, int],
    *,
    length_unit: str,
    collector: Optional[Union[PrescribedChargeSheet, GroundedPlanarCollector]] = None,
    ambient_relative_permittivity: float = 1.0,
    approximation_opening_angle: float = 0.45,
) -> "PreparedElectrostaticLoads":
    """Prepare an approximate fixed-charge plan for guarded geometry updates.

    Use the returned plan's evaluate(graph) on the same charged-edge topology.
    Reprepare explicitly if the plan's separation/work guard rejects a new
    geometry. Free space, prescribed sheet or bare ground; no charge redistribution.
    """
    from ._electrostatic_plan import prepare
    return prepare(graph, edge_charge_C, fiber_id_by_edge, length_unit=length_unit,
                   collector=collector, eps_r=ambient_relative_permittivity,
                   opening=approximation_opening_angle)
