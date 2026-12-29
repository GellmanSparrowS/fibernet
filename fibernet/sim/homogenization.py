# SPDX-License-Identifier: MIT
"""Reference periodic-cell homogenization of axial and welded fiber networks."""

from dataclasses import dataclass

import numpy as np

from ._periodic_truss import periodic_truss_stiffness
from ._periodic_frame import (PeriodicFrameHomogenization, PeriodicFrameIterativeHomogenization, PeriodicFrameThermoelastic,
    PeriodicFrameViscoelastic, PeriodicFrameRelaxation, PeriodicFrameCreep, homogenize_periodic_creep_frame, homogenize_periodic_frame,
    homogenize_periodic_viscoelastic_frame, homogenize_periodic_relaxation_frame)
from fibernet.units import LENGTH_FACTORS

from ._linear_periodic_history import (PeriodicFrameHistory, PeriodicFrameHistoryCase,
    homogenize_periodic_frame_history, homogenize_periodic_frame_history_cases)

__all__ = ["PeriodicTrussHomogenization", "homogenize_periodic_truss", "PeriodicFrameHomogenization", "PeriodicFrameIterativeHomogenization", "PeriodicFrameThermoelastic", "PeriodicFrameViscoelastic", "PeriodicFrameRelaxation", "PeriodicFrameCreep", "homogenize_periodic_creep_frame", "homogenize_periodic_relaxation_frame", "homogenize_periodic_viscoelastic_frame", "homogenize_periodic_frame", "PeriodicFrameHistory", "PeriodicFrameHistoryCase", "homogenize_periodic_frame_history", "homogenize_periodic_frame_history_cases"]


@dataclass(frozen=True)
class PeriodicTrussHomogenization:
    """Cell stiffness and numerical consistency in engineering Voigt order."""

    stiffness: np.ndarray
    affine_stiffness: np.ndarray
    stress_stiffness: np.ndarray
    voigt_order: tuple[str, ...]
    stiffness_unit: str
    cell_measure_SI: float
    compatibility_rank: int
    equilibrium_relative: float
    energy_stress_relative: float


def homogenize_periodic_truss(graph, box, axial_rigidity_N, image_shift, *, length_unit):
    """Compute the relaxed stiffness of an orthogonal periodic axial truss.

    The StructureGraph supplies straight edges and stable IDs. The box uses
    the same explicitly declared length unit as its coordinates. Masked box
    arrays (including all-False masks) are not supported. Supply EA
    (newtons) for every edge, and integer box translations of node_j relative
    to node_i by stable edge ID; unlisted image shifts are zero. No minimum
    image or automatic periodic pairing is inferred.

    Periodic microscopic displacements minimize quadratic axial energy.
    Translation gauges and zero-energy modes need no artificial restraints.
    Engineering strain order is xx, yy, xy in 2D and xx, yy, zz, yz, xz, xy
    in 3D. Results are N/m for a 2D cell and Pa for a 3D cell. They are small-
    strain tangent moduli, not finite-strain, beam-bending, contact or RVE
    convergence predictions. The dense reference calculation admits at most
    64 edges and 192 displacement coordinates per connected component,
    with additional size and conditioning checks. Exact rank refers to the
    represented input geometry; unresolved weighted rank is rejected.

    The equilibrium and energy-stress values measure numerical consistency
    of the projection, not independent experimental validation.
    """
    C, S, rank, diag = periodic_truss_stiffness(
        graph, box, axial_rigidity_N, image_shift, length_unit=length_unit)
    affine = diag["affine_stiffness"]
    for arr in (C, S, affine):
        arr.setflags(write=False)
    is_2d = graph.dimension == 2
    order = ("xx", "yy", "xy") if is_2d else ("xx", "yy", "zz", "yz", "xz", "xy")
    return PeriodicTrussHomogenization(
        C, affine, S, order, "N/m" if is_2d else "Pa",
        float(np.prod(np.asarray(box, float)*LENGTH_FACTORS[length_unit])),
        int(rank), diag["equilibrium_relative"], diag["hill_mandel_relative"])
