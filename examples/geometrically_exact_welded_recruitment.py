# SPDX-License-Identifier: MIT
"""Tensile recruitment in a synthetic spatial welded frame.

Three chevrons meet at a shared tip. An optional middle ring has the same
summed circular-section rod volume as the unbraced frame after all braced
radii are scaled together; individual section properties therefore change.
Volume is a rod inventory, not the volume of a solid union at welds.
The matched ring is only a low-load control. At higher loads, native
mesh and load-step choices did not consistently recover the same
equilibrium; the default example therefore makes no high-load braced claim.
Separately, --diagnose-braced-equilibrium tests one converged 0.2 N state
with two-sided admissible perturbations at three finite amplitudes. These
are numerical evidence against local energy stability, not a proof of
infinitesimal instability or a classification of other equilibria. The
example does not determine a critical load.

A dead tensile point force is applied along the reference x direction.
The relaxed response illustrates geometric stiffening and changing energy
partition, not a converged crossover load, a stability check, a contact
model, or a material failure prediction. Requires optional Exudyn 1.14.6.
"""
import argparse
import json
from numbers import Real

import numpy as np
from scipy.linalg import logm
from scipy.spatial.transform import Rotation

from fibernet import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d

SPAN_M = .006
YOUNG_PA, POISSON = 1e9, .30
NODE_ID, EDGE_ID = 2**54+31, 2**55+37
LOADS_N = (.001, .2, .5)


def fixture(braced=False, bisect_reference=False):
    if type(braced) is not bool or type(bisect_reference) is not bool:
        raise ValueError("reference flags must be bool")
    angles = 2*np.pi*np.arange(3)/3
    radial = np.c_[np.zeros(3), np.cos(angles), np.sin(angles)]
    points = np.r_[.00023*radial, .00093*radial+[SPAN_M/2,0,0], [[SPAN_M,0,0]]]
    ends = [(i,i+3) for i in range(3)] + [(i+3,6) for i in range(3)]
    radii = [55e-6]*6

    def inventory():
        return sum(np.pi*r*r*np.linalg.norm(points[b]-points[a])
                   for (a,b),r in zip(ends,radii))

    target = inventory()
    if braced:
        ends += [(3,4),(4,5),(5,3)]
        radii += [13e-6]*3
    radius_scale = float(np.sqrt(target/inventory()))
    radii = [radius_scale*r for r in radii]
    if bisect_reference:
        original, ends = ends, []
        for a,b in original:
            m = len(points)
            points = np.vstack((points, (points[a]+points[b])/2))
            ends.extend(((a,m),(m,b)))
        radii = [r for r in radii for _ in range(2)]
    graph = StructureGraph.from_dict(dict(
        dimension=3,
        nodes=[dict(id=NODE_ID+i, position=x.tolist()) for i,x in enumerate(points)],
        edges=[dict(id=EDGE_ID+i,node_i=NODE_ID+a,node_j=NODE_ID+b,radius=r)
               for i,((a,b),r) in enumerate(zip(ends,radii))],
    ))
    return graph, inventory(), radius_scale


def _accumulate_section_energies(energy, xyz, directors, lengths, radius):
    shear = YOUNG_PA/(2*(1+POISSON))
    area, inertia = np.pi*radius*radius, np.pi*radius**4/4
    stiffness = np.array([YOUNG_PA*area, .9*shear*area, .9*shear*area,
                          2*shear*inertia, YOUNG_PA*inertia, YOUNG_PA*inertia])
    for i,length in enumerate(lengths):
        transform = np.eye(4)
        transform[:3,:3] = directors[i].T @ directors[i+1]
        transform[:3,3] = directors[i].T @ (xyz[i+1]-xyz[i])
        logarithm = np.real_if_close(logm(transform))
        if np.iscomplexobj(logarithm) or not np.isfinite(logarithm).all():
            raise ValueError("unresolved native screw segment")
        extension = np.r_[logarithm[:3,3]-[length,0.,0.],
                          logarithm[[2,0,1],[1,2,0]]]
        energy += .5*stiffness*extension**2/length


def section_energies(result, graph):
    """Reconstruct straight-member axial, shear, torsion and bending energies."""
    energy = np.zeros(6)
    for key,geometry in result.edge_geometry.items():
        _accumulate_section_energies(
            energy, geometry.centerline_nodes_relative_m, geometry.station_director_matrices,
            geometry.initial_segment_arc_lengths_m, graph.edges[key].radius,
        )
    return energy


def evaluate(force_N, *, braced=False, subdivisions=4, load_steps=40, bisect_reference=False):
    if not isinstance(force_N,Real) or isinstance(force_N,(bool,np.bool_)) or not 0 < force_N <= .5:
        raise ValueError("expected a positive bounded tensile load in N")
    if braced and force_N != LOADS_N[0]:
        raise ValueError("the matched ring is a 1 mN control only")
    graph, volume, scale = fixture(braced, bisect_reference)
    result = solve_geometrically_exact_frame_3d(
        graph, length_unit="m", fixed_node_ids=tuple(NODE_ID+i for i in range(3)),
        forces_by_id={NODE_ID+6:[float(force_N),0.,0.]},
        material_override=Material(youngs_modulus=YOUNG_PA,poissons_ratio=POISSON),
        subdivisions=subdivisions, load_steps=load_steps,
    )
    energy = section_energies(result,graph)
    np.testing.assert_allclose(energy.sum(),result.strain_energy_J,rtol=2e-8,atol=1e-20)
    tip = result.displacements_m[result.node_ids.index(NODE_ID+6)]
    return dict(
        force_N=float(force_N), braced=braced, bisect_reference=bisect_reference,
        rod_volume_m3=volume, radius_scale=scale,
        tip_extension_m=float(tip[0]), strain_energy_J=result.strain_energy_J,
        axial_fraction=float(energy[0]/energy.sum()), bending_fraction=float(energy[4:].sum()/energy.sum()),
        force_balance_N=result.force_residual_N, moment_balance_Nm=result.moment_residual_Nm,
        weld_gap_m=result.maximum_weld_gap_m,
    )


def diagnose_braced_equilibrium():
    """Measure finite energy changes, not certify infinitesimal instability."""
    graph, volume, _ = fixture(braced=True)
    force_N = .2
    result = solve_geometrically_exact_frame_3d(
        graph, length_unit="m", fixed_node_ids=tuple(NODE_ID+i for i in range(3)),
        forces_by_id={NODE_ID+6:[force_N,0.,0.]},
        material_override=Material(youngs_modulus=YOUNG_PA,poissons_ratio=POISSON),
        subdivisions=8, load_steps=96,
    )
    tip = result.displacements_m[result.node_ids.index(NODE_ID+6)]
    if not 0 < tip[0] < 1e-4:
        raise ValueError("the diagnostic did not return its intended short-extension equilibrium")
    np.testing.assert_allclose(section_energies(result,graph).sum(),
                               result.strain_energy_J,rtol=2e-8,atol=1e-20)
    ring_id = EDGE_ID+6
    geometry = result.edge_geometry[ring_id]
    xyz, directors = geometry.centerline_nodes_relative_m, geometry.station_director_matrices
    lengths = geometry.initial_segment_arc_lengths_m
    radius = graph.edges[ring_id].radius
    chord = xyz[-1]-xyz[0]
    span = np.linalg.norm(chord)
    direction = chord/span
    n = np.array([1.,0.,0.])-direction[0]*direction
    n /= np.linalg.norm(n)
    axis = np.cross(direction,n)
    t = np.linspace(0.,1.,len(xyz))
    bow = np.sin(np.pi*t)**2
    slope = (np.pi/span)*np.sin(2*np.pi*t)
    bow[[0,-1]] = slope[[0,-1]] = 0.

    def ring_energy(displacement):
        x = xyz + displacement*bow[:,None]*n
        Q = Rotation.from_rotvec(
            np.arctan(displacement*slope)[:,None]*axis
        ).as_matrix() @ directors
        # All other edges, including the dead load point, are untouched.
        np.testing.assert_array_equal(x[[0,-1]],xyz[[0,-1]])
        np.testing.assert_array_equal(Q[[0,-1]],directors[[0,-1]])
        e = np.zeros(6)
        _accumulate_section_energies(e,x,Q,lengths,radius)
        return float(e.sum())

    U0 = ring_energy(0.)
    perturbations = []
    for amplitude_m in (1e-6,.5e-6,.25e-6):
        plus, minus = (ring_energy(h)-U0 for h in (amplitude_m,-amplitude_m))
        # The changes in stored energy equal changes in total potential
        # because the position of the loaded node does not change.
        if not np.isfinite([plus,minus]).all() or not plus < 0. or not minus < 0.:
            raise ValueError("no resolved two-sided downhill direction on the returned equilibrium")
        perturbations.append(dict(amplitude_m=amplitude_m,
            delta_potential_plus_J=plus, delta_potential_minus_J=minus,
            negative_directional_second_difference_N_per_m=(plus+minus)/amplitude_m**2))
    return dict(
        diagnosis="two_sided_downhill_perturbation", force_N=force_N,
        tip_extension_m=float(tip[0]), rod_volume_m3=volume,
        strain_energy_J=result.strain_energy_J, force_balance_N=result.force_residual_N,
        moment_balance_Nm=result.moment_residual_Nm, perturbations=perturbations,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose-braced-equilibrium", action="store_true",
                        help="look for one downhill direction at the specified dead-load equilibrium")
    options = parser.parse_args()
    if options.diagnose_braced_equilibrium:
        print(json.dumps(diagnose_braced_equilibrium(),allow_nan=False))
    else:
        for force in LOADS_N:
            print(json.dumps(evaluate(force),allow_nan=False))
        print(json.dumps(evaluate(LOADS_N[0],braced=True),allow_nan=False))
