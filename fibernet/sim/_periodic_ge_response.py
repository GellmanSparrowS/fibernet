# SPDX-License-Identifier: MIT
"""Finite-deformation response of a bounded welded periodic frame."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from .geometrically_exact import _load_native_solver


@dataclass(frozen=True)
class PeriodicFrameStationGeometry:
    """Native stations relative to the origin, in lifted edge order.

    Station matrices contain absolute native world directors as columns,
    distinct from relative node rotations. The first director is not
    necessarily parallel to the deformed centerline in a shear-deformable
    model. Consecutive poses define a screw segment, not a straight chord.
    """
    centerline_nodes_relative_m: np.ndarray
    station_director_matrices: np.ndarray
    initial_segment_arc_lengths_m: np.ndarray
    deformed_segment_arc_lengths_m: np.ndarray


@dataclass(frozen=True)
class PeriodicFrameResponse:
    """Detached finite-deformation equilibrium with immutable SI arrays.

    Lattice vectors are columns. Deformed representative node positions
    are expressed relative to geometry_origin_m. Node rotation matrices
    act on reference world vectors, in node_ids order. Edge station
    geometry already includes each edge's periodic image lift.
    """
    node_ids: tuple[int, ...]
    node_positions_relative_m: np.ndarray
    node_rotation_matrices: np.ndarray
    edge_geometry: Mapping[int, PeriodicFrameStationGeometry]
    geometry_origin_m: np.ndarray
    deformed_cell_m: np.ndarray
    first_piola_Pa: np.ndarray
    reference_volume_m3: float
    strain_energy_J: float
    macro_work_J: float
    macro_work_error_J: float
    translation_gauge_reaction_N: float
    periodic_translation_error_m: float
    periodic_rotation_error: float
    periodic_angular_balance_residual_Pa: float
    accepted_steps: int
    minimum_chart_margin: float
    tangent_Pa: Optional[np.ndarray] = None


def _freeze(array):
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def solve_periodic_frame_response(
    graph: StructureGraph, cell: ArrayLike, image_shift: Mapping[int, Sequence[int]],
    deformation_gradient: ArrayLike, *, length_unit: str,
    material_override: Optional[Union[Material, Mapping[int, Material]]] = None,
    subdivisions: int = 4, load_steps: int = 40, return_tangent: bool = False,
    reference_tolerance_m: Optional[float] = None,
) -> PeriodicFrameResponse:
    """Solve quasi-static, geometrically nonlinear response at prescribed F.

    The right-handed 3×3 cell uses Graph length units and column lattice
    vectors. Image shifts are integer triples keyed by edge ID, applied to
    the end of a directed edge; omitted shifts are zero. Curved edge
    internal_points use absolute Graph-unit positions in the unwrapped
    chart from the start representative to its lifted end. Curves require
    explicit reference_tolerance_m (SI); tangent remains straight-only.
    The tolerance checks reference geometry, not convergence of stresses.
    F is the world
    deformation gradient, so the deformed lattice is F @ cell. Node
    fluctuations and relative rotations are periodic. One node fixes
    translation only.

    Supports a single connected 3D component with winding rank at least
    two, circular reference beams, isotropic elastic material,
    shifts in [-16, 16], and norm(F-I, 2) <= 0.15. P annihilates the
    orthogonal complement of the physical winding span. The pilot is
    limited to 64 source edges and 256 native elements.

    F(t)=I+t(F-I) is followed without a uniqueness or stability guarantee.
    First Piola stress is per original cell volume (Pa); it need not be
    symmetric. Macro work uses trapezoidal quadrature, and its error against
    strain energy is a step-size diagnostic, not a convergence certificate.
    Request return_tangent only with optional JAX CPU support. tangent_Pa
    is the 9-by-9 derivative of first Piola stress with respect to F, both
    flattened in row-major order (not a Voigt tensor). It is local to the
    accepted finite-F branch and rejects an unresolved micro Hessian.
    No contact, fracture, or nonlinear material. Requires the optional
    Exudyn extra (Exudyn 1.14.6), like the other native GE frame solve.
    """
    if not isinstance(graph, StructureGraph) or len(graph.nodes) < 2 or graph.dimension != 3:
        raise ValueError("expected a nonempty three-dimensional StructureGraph")
    if type(return_tangent) is not bool:
        raise ValueError("return_tangent must be a bool")
    if return_tangent:
        try:
            curved = any(e.internal_points is not None and len(e.internal_points) for e in graph.edges.values())
        except TypeError as exc:
            raise ValueError("invalid curve interior") from exc
        if curved:
            raise ValueError("curved periodic reference does not support straight-reference tangent")
        from ._periodic_ge_tangent import forward_tangent
    solve = _load_native_solver()
    result = solve(
        graph, length_unit=length_unit, fixed_node_ids=(min(graph.nodes),),
        material_override=material_override, subdivisions=subdivisions, load_steps=load_steps,
        reference_tolerance_m=reference_tolerance_m,
        _periodic=(cell, image_shift, deformation_gradient), _capture_tangent=return_tangent,
    )
    tangent = _freeze(forward_tangent(graph, result)) if return_tangent else None
    ids = tuple(sorted(result["node_pose_by_id"]))
    poses = result["node_pose_by_id"]
    geometry = {
        eid: PeriodicFrameStationGeometry(*map(_freeze, station))
        for eid, station in result["edge_station_pose_by_id"].items()
    }
    return PeriodicFrameResponse(
        node_ids=ids,
        node_positions_relative_m=_freeze(np.array([poses[i][0] for i in ids])),
        node_rotation_matrices=_freeze(np.array([poses[i][1] for i in ids])),
        edge_geometry=MappingProxyType(geometry),
        geometry_origin_m=_freeze(result["geometry_origin_m"]),
        deformed_cell_m=_freeze(result["deformed_cell_m"]),
        first_piola_Pa=_freeze(result["first_piola_Pa"]),
        reference_volume_m3=result["reference_volume_m3"],
        strain_energy_J=result["strain_energy_J"],
        macro_work_J=result["macro_work_J"],
        macro_work_error_J=result["macro_work_error_J"],
        translation_gauge_reaction_N=result["translation_gauge_reaction_N"],
        periodic_translation_error_m=result["periodic_translation_error_m"],
        periodic_rotation_error=result["periodic_rotation_error"],
        periodic_angular_balance_residual_Pa=result["periodic_angular_balance_residual_Pa"],
        accepted_steps=result["accepted_steps"],
        minimum_chart_margin=result["accepted_chart_margin"],
        tangent_Pa=tangent,
    )
