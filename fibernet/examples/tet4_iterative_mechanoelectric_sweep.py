# SPDX-License-Identifier: MIT
"""Compute the resistance of a fused lattice over a small proportional stroke sweep.

Run after installing FiberNet with the solid-iterative extra:
python -m fibernet.examples.tet4_iterative_mechanoelectric_sweep [--refinement {3,4,5}] [--initial-slope]
"""
from dataclasses import replace
from math import fsum, isclose, log
import argparse
import json
import numpy as np

from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_dc_tet4
from fibernet.sim.tet4_resistance_attribution import (
    _power_weighted_strain, tet4_geometric_resistance_sensitivity,
)
from .tet4_mechanoelectric_looped_network import _bundle, _fixture, _lattice


def _reference_mechanics(refinement):
    points,tets=_lattice(refinement=refinement)
    mesh=_bundle(points,tets,'stiff_half')
    high,grip,fixed,electrodes,_=_fixture(mesh)
    stroke_m=1.5e-6
    displacement={nid:{'x':stroke_m} for nid in grip}
    mech=solve_static_tet4(mesh,forces_by_id={},fixed_dofs_by_id=fixed,
                           prescribed_displacements_m_by_id=displacement,
                           solver='amg-cg')
    reaction=fsum(mech.reaction_N[high,0])
    if reaction <= 0 or not isclose(mech.strain_energy_J,.5*reaction*stroke_m,rel_tol=1e-8):
        raise ValueError("Calculated grip reaction and elastic energy disagree")
    return mesh,high,electrodes,stroke_m,mech,reaction


def run(*, refinement=3):
    mesh,high,electrodes,stroke_m,mech,reaction=_reference_mechanics(refinement)
    points,tets=mesh.points,mesh.tetrahedra
    xyz=points[tets]
    initial_vol=np.linalg.det(xyz[:,1:]-xyz[:,:1])
    result=[]
    for fraction in (-1.,-.5,0.,.5,1.):
        # Fixed linear elasticity and zero preload: any proportional signed
        # stroke has the same displacement shape. DC is solved at each shape.
        deformed=points + (1000.*fraction)*mech.displacement_m
        tet=deformed[tets]
        volume=np.linalg.det(tet[:,1:]-tet[:,:1])
        if not np.all(np.isfinite(volume) & (volume*initial_vol > 0.)):
            raise ValueError("Stroke would invert or collapse a solid cell")
        dc=solve_dc_tet4(replace(mesh,points=deformed),
                        conductivity_S_per_m_by_material=dict.fromkeys(mesh.materials,1.),
                        electrode_voltage_V_by_id=electrodes,solver='cg')
        current=fsum(dc.electrode_current_into_solid_A[high])
        if not current>0.:
            raise ValueError("Expected positive current at the high electrode")
        result.append(dict(stroke_m=stroke_m*fraction, reaction_N=reaction*fraction,
                    strain_energy_J=mech.strain_energy_J*fraction**2, resistance_ohm=1./current))
    return dict(nodes=len(points),tetrahedra=len(tets),states=result)


def run_initial_slope(*, refinement=3):
    """Find the zero-stroke geometry tangent at fixed conductivity and voltage.

    The DC potential minimizes Joule power at the reference geometry, so
    its own variation contributes zero to the first-order energy balance.
    The two terms are power-weighted strain along and across local current.
    This does not approximate the resistance at a finite stroke.
    """
    mesh, high, electrodes, stroke_m, mechanical, _ = _reference_mechanics(refinement)
    dc = solve_dc_tet4(mesh, conductivity_S_per_m_by_material=dict.fromkeys(mesh.materials, 1.),
                       electrode_voltage_V_by_id=electrodes, solver='cg')
    if not (np.array_equal(mesh.cell_ids, dc.cell_ids) and
            np.array_equal(mesh.node_ids, mechanical.node_ids) and
            np.array_equal(mesh.node_ids, dc.node_ids)):
        raise ValueError("Reference mechanics and DC must share the mesh row IDs")
    current = fsum(dc.electrode_current_into_solid_A[high])
    voltage_span = max(electrodes.values()) - min(electrodes.values())
    power = fsum(dc.joule_power_W_by_cell)
    if current <= 0 or power <= 0 or not isclose(power, current * voltage_span, rel_tol=3e-8):
        raise ValueError("Reference power and electrode current disagree")
    along, cross = _power_weighted_strain(mesh.points * 1.e-3, mesh.tetrahedra,
                                          mechanical.displacement_m, dc.current_density_A_per_m2,
                                          dc.joule_power_W_by_cell)
    scale = power * (stroke_m * 1.e6)
    return dict(nodes=len(mesh.points), tetrahedra=len(mesh.tetrahedra),
                resistance_at_zero_ohm=voltage_span / current,
                current_aligned_stretch_per_um=along / scale,
                transverse_contraction_per_um=cross / scale,
                relative_resistance_slope_per_um=(along + cross) / scale)


def run_electrode_axes(*, refinement=3):
    """Compare axial and transverse two-terminal resistance under the same x load."""
    mesh, _, _, _, mechanical, reaction_N = _reference_mechanics(refinement)
    if not np.array_equal(mesh.node_ids, mechanical.node_ids):
        raise ValueError("Mechanical displacement rows must match mesh IDs")
    motion_m_per_N = mechanical.displacement_m / reaction_N
    force_N, span_V = .5, 1.
    rest = mesh.points[mesh.tetrahedra]
    det0 = np.linalg.det(rest[:, 1:] - rest[:, :1])
    geometries = []
    for applied_N in (-force_N, force_N):
        points_mm = mesh.points + (1000. * applied_N) * motion_m_per_N
        cells = points_mm[mesh.tetrahedra]
        det = np.linalg.det(cells[:, 1:] - cells[:, :1])
        if not np.all(np.isfinite(det) & (det * det0 > 0.)):
            raise ValueError("Load would invert or collapse a solid cell")
        geometries.append(replace(mesh, points=points_mm))

    conductivity = dict.fromkeys(mesh.materials, 1.)
    directions = {}
    for axis, name in enumerate("xyz"):
        coord = mesh.points[:, axis]
        low, high = coord == coord.min(), coord == coord.max()
        voltages = {**dict.fromkeys(map(int, mesh.node_ids[low]), 0.),
                    **dict.fromkeys(map(int, mesh.node_ids[high]), span_V)}
        settings = dict(conductivity_S_per_m_by_material=conductivity,
                        electrode_voltage_V_by_id=voltages, solver="cg")
        tangent = tet4_geometric_resistance_sensitivity(
            mesh, motion_m_per_N, node_ids=mechanical.node_ids, **settings,
        )
        resistance = []
        max_balance_error = 0.
        for shape in geometries:
            field = solve_dc_tet4(shape, **settings)
            if not np.array_equal(field.node_ids, mesh.node_ids):
                raise ValueError("Electrical current rows must match mesh IDs")
            curr = field.electrode_current_into_solid_A
            into_high, into_low = fsum(curr[high]), fsum(curr[low])
            power = fsum(field.joule_power_W_by_cell)
            if not (into_high > 0. > into_low and power > 0.):
                raise ValueError("Current must flow from the high-voltage electrode")
            current_error = abs(into_high + into_low) / into_high
            work_W = into_high * span_V
            power_error = abs(power - work_W) / work_W
            balance = max(current_error, power_error)
            if balance > 1e-7:
                raise ValueError("Electrode currents and electrical power disagree")
            max_balance_error = max(max_balance_error, balance)
            resistance.append(span_V / into_high)
        minus, plus = resistance
        finite = (log(plus) - log(minus)) / (2. * force_N)
        directions[name] = dict(
            reference_resistance_ohm=tangent.reference_ohm,
            electrode_node_counts=[int(low.sum()), int(high.sum())],
            observed_resistance_ohm=resistance,
            relative_resistance_change=[r / tangent.reference_ohm - 1. for r in resistance],
            initial_log_resistance_derivative_per_N=tangent.log_derivative,
            central_log_resistance_slope_per_N=finite,
            current_aligned_term_per_N=tangent.current_aligned_log_derivative,
            transverse_term_per_N=tangent.transverse_log_derivative,
            max_current_or_power_relative_error=max_balance_error,
        )
    return dict(nodes=len(mesh.points), tetrahedra=len(mesh.tetrahedra),
                mechanical_load_axis="x", signed_grip_reaction_N=[-force_N, force_N],
                conductivity_S_per_m=1., electrode_voltage_span_V=span_V,
                scope="fixed-conductivity two-terminal resistance, fixed reference electrode IDs",
                electrodes_by_axis=directions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--initial-slope", action="store_true",
                       help="compute only d(R/R0)/d(stroke) at zero stroke")
    modes.add_argument("--electrode-axes", action="store_true",
                       help="compare x, y and z electrodes at the same signed x-grip force")
    parser.add_argument("--refinement", type=int, choices=(3, 4, 5), default=3,
                        help="subdivisions per voxel axis: 28,512 (default), "
                             "67,584, or 132,000 tetrahedra")
    args = parser.parse_args(argv)
    solve = (run_electrode_axes if args.electrode_axes else
             run_initial_slope if args.initial_slope else run)
    result = solve(refinement=args.refinement)
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
