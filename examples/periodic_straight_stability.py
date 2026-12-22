"""A converged straight periodic equilibrium can have a downhill mode.

The example uses a fixed-cell admissible displacement and rotation of one
beam's interior stations. Negative analytical curvature rules out a local
minimum of this discrete energy; it does not determine continuum stability
or provide a critical-load or postbuckling solver.
The optional --imperfection-study compares different stress-free reference
shapes under the same periodic displacement. A reproducible deflected
equilibrium is not a certified stable postbuckling branch.
Requires the optional native Exudyn backend; the study also checks the
optional microscopic tangent gate.
"""

import argparse
import importlib.util
import json
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import solve_periodic_frame_response


CELL_LENGTH_M = 4e-3
RADIUS_M = 22e-6
YOUNG_PA = 9e8
POISSON = .31
AMPLITUDES_M = (1e-6, .5e-6, .25e-6)


def make_frame():
    """Three winding loops welded at their origin, with an oblique link."""
    base = 2**54 + 20
    xyz = CELL_LENGTH_M * np.array([
        [0, 0, 0], [.5, 0, 0], [0, 1/3, 0], [0, 2/3, 0],
        [0, 0, 1/3], [0, 0, 2/3],
    ])
    members = [
        (0, 1, (0, 0, 0)), (1, 0, (1, 0, 0)),
        (0, 2, (0, 0, 0)), (2, 3, (0, 0, 0)), (3, 0, (0, 1, 0)),
        (0, 4, (0, 0, 0)), (4, 5, (0, 0, 0)), (5, 0, (0, 0, 1)),
        (3, 5, (0, 0, 0)),
    ]
    nodes = [dict(id=base+i, position=x.tolist()) for i, x in enumerate(xyz)]
    edges = [dict(id=base+200+i, node_i=base+a, node_j=base+b,
                  radius=RADIUS_M*(.8 if i == 8 else 1.))
             for i, (a, b, _) in enumerate(members)]
    shifts = {e["id"]: shift for e, (_, _, shift) in zip(edges, members)}
    return StructureGraph.from_dict(dict(dimension=3, nodes=nodes, edges=edges)), shifts


def _left_jacobian(w):
    x, y, z = w
    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    t = np.linalg.norm(w)
    if t < 1e-4:
        a, b = .5-t*t/24, 1/6-t*t/120
    else:
        a, b = (1-np.cos(t))/t**2, (t-np.sin(t))/t**3
    return np.eye(3) + a*K + b*(K@K)


def _beam_energy(x, Q, lengths, radius):
    area, I = np.pi*radius**2, np.pi*radius**4/4
    E, G = YOUNG_PA, YOUNG_PA/(2*(1+POISSON))
    section = np.array([E*area, .9*G*area, .9*G*area, 2*G*I, E*I, E*I])
    U = 0.
    for i, ell in enumerate(lengths):
        w = Rotation.from_matrix(Q[i].T@Q[i+1]).as_rotvec()
        v = np.linalg.solve(_left_jacobian(w), Q[i].T@(x[i+1]-x[i]))
        strain_length = np.r_[v-[ell, 0., 0.], w]
        U += .5 * (section @ strain_length**2) / ell
    return float(U)


def evaluate(axial_strain, subdivisions, amplitudes_m=AMPLITUDES_M):
    graph, shifts = make_frame()
    q = solve_periodic_frame_response(
        graph, CELL_LENGTH_M*np.eye(3), shifts, np.diag([1+axial_strain, 1., 1.]),
        length_unit="m", material_override=Material(youngs_modulus=YOUNG_PA, poissons_ratio=POISSON),
        subdivisions=subdivisions, load_steps=32,
    )
    a, b = tuple(sorted(q.edge_geometry))[:2]
    members = (q.edge_geometry[a], q.edge_geometry[b])
    poses = [(s.centerline_nodes_relative_m, s.station_director_matrices,
              s.initial_segment_arc_lengths_m) for s in members]
    U0 = _beam_energy(*poses[0], RADIUS_M)
    # The other axis loops and brace are unchanged by pure axial X compression.
    U = U0 + _beam_energy(*poses[1], RADIUS_M)
    x, Q, lens = poses[0]
    t = np.linspace(0., 1., len(x))
    ell_current = np.linalg.norm(x[-1] - x[0])
    deltas = []
    for h in amplitudes_m:
        pair = []
        for amp in (h, -h):
            y = x.copy()
            y[:, 2] += amp*np.sin(np.pi*t)**2
            y[[0, -1]] = x[[0, -1]]
            r = np.zeros_like(x)
            r[:, 1] = -np.arctan(amp*np.pi*np.sin(2*np.pi*t)/ell_current)
            r[[0, -1]] = 0.
            pair.append(_beam_energy(y, Rotation.from_rotvec(r).as_matrix()@Q, lens, RADIUS_M)-U0)
        deltas.append(tuple(pair))
    return q, float(U), np.asarray(deltas)


def straight_direction_curvature(station, radius=RADIUS_M):
    """Analytical d²U/dh² in N/m for this +X straight branch and sin² mode."""
    x = station.centerline_nodes_relative_m
    Q = station.station_director_matrices
    ell = station.initial_segment_arc_lengths_m
    chords = np.diff(x, axis=0)
    if (len(x) < 3 or x.shape != (len(ell)+1, 3) or Q.shape != (len(x), 3, 3)
            or not (np.isfinite(x).all() and np.isfinite(Q).all() and np.isfinite(ell).all())
            or np.any(ell <= 0) or np.any(chords[:, 0] <= 0)
            or np.max(abs(chords[:, 1:])) > 1e-13 or np.max(abs(Q-Q[0])) > 1e-11
            or np.linalg.norm(Q[0, :, 0]-[1., 0., 0.]) > 1e-11
            or np.linalg.norm(Q[0].T@Q[0]-np.eye(3)) > 1e-11
            or abs(np.linalg.det(Q[0])-1.) > 1e-11):
        raise ValueError("expected a straight +X member with constant proper directors")

    t = np.linspace(0., 1., len(x))
    f = np.sin(np.pi*t)**2
    g = np.pi*np.sin(2*np.pi*t)/(x[-1, 0]-x[0, 0])
    f[[0, -1]] = g[[0, -1]] = 0.
    df, dg = np.diff(f), np.diff(g)
    mid = .5*(g[1:]+g[:-1])
    d0 = chords[:, 0]
    # The axial screw displacement is d0 + a2*h² + O(h⁴).
    # The transverse magnitude at first order is |h*(df-d0*mid)|.
    a2 = mid*df-d0*(.5*mid**2-dg**2/24)
    area, I = np.pi*radius**2, np.pi*radius**4/4
    E, G = YOUNG_PA, YOUNG_PA/(2*(1+POISSON))
    geometric = 2*E*area*(d0-ell)*a2
    shear = .9*G*area*(df-d0*mid)**2
    bending = E*I*dg**2
    return float(np.sum((geometric+shear+bending)/ell))


def make_bowed_frame(split, amplitude_m):
    """Split the two X-winding members into oppositely bowed straight chords."""
    if type(split) is not int or split not in (4,8):
        raise ValueError("split must be 4 or 8")
    if (isinstance(amplitude_m,(bool,np.bool_)) or not isinstance(amplitude_m,Real)
            or not np.isfinite(amplitude_m) or abs(amplitude_m)>2e-6):
        raise ValueError("amplitude must be between -2 and +2 micrometres")
    parent, shifts = make_frame()
    graph = parent.to_dict()
    nodes = graph["nodes"]
    coords = {n["id"]:np.array(n["position"]) for n in nodes}
    edges, image, chains = [], {}, []
    for k,e in enumerate(graph["edges"]):
        eid = e["id"]
        if k>=2:
            edges.append(e)
            image[eid]=shifts[eid]
            continue
        a,b=e["node_i"],e["node_j"]
        X,Y=coords[a],coords[b]+CELL_LENGTH_M*np.array(shifts[eid])
        rows=[a]
        for i in range(1,split):
            t=i/split
            x=(1-t)*X+t*Y+np.array([0.,0.,(-1)**k*float(amplitude_m)*np.sin(np.pi*t)])
            node=2**56+100*k+i
            nodes.append(dict(id=node,position=x.tolist()))
            rows.append(node)
        rows.append(b)
        chain=[]
        for i in range(split):
            key=2**57+100*k+i
            chain.append(key)
            edges.append(dict(e,id=key,node_i=rows[i],node_j=rows[i+1]))
            image[key]=(0,0,0) if i+1<split else shifts[eid]
        chains.append(chain)
    return StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=edges)),image,chains


def bowed_equilibrium(amplitude_m, split=4, steps=96, *, axial_strain=-.02, check_tangent=False):
    """Compare prescribed periodic compression on a synthetic reference shape."""
    graph, shifts, chains=make_bowed_frame(split,amplitude_m)
    material=Material(youngs_modulus=YOUNG_PA,poissons_ratio=POISSON)
    options=dict(length_unit="m",material_override=material,subdivisions=4,load_steps=steps)
    args=(graph,CELL_LENGTH_M*np.eye(3),shifts,np.diag([1+axial_strain,1.,1.]))
    q=solve_periodic_frame_response(*args,**options)
    U=sum(_beam_energy(s.centerline_nodes_relative_m,s.station_director_matrices,
        s.initial_segment_arc_lengths_m,graph.edges[e].radius) for e,s in q.edge_geometry.items())
    np.testing.assert_allclose(U,q.strain_energy_J,rtol=2e-9)
    def vertices(chain):
        x=[q.edge_geometry[e].centerline_nodes_relative_m for e in chain]
        return np.concatenate([p[:-1] for p in x]+[x[-1][-1:]])
    bow=[]
    for chain in chains:
        x=vertices(chain)
        mid=(x-np.linspace(x[0],x[-1],len(x)))[len(x)//2,1:]
        bow.append((mid*1e6).tolist())
    gate=None
    if check_tangent and not all(importlib.util.find_spec(name) for name in ("jax","jaxlib")):
        gate="optional_provider_unavailable"
    elif check_tangent:
        try:
            solved=solve_periodic_frame_response(*args,**options,return_tangent=True)
        except ValueError as exc:
            if str(exc)!="negative or unresolved periodic micro mode":
                raise
            gate="negative_or_unresolved"
        else:
            if solved.tangent_Pa is None:
                raise RuntimeError("requested tangent was not returned")
            gate="returned"
    return dict(amplitude_um=float(amplitude_m)*1e6,segments_per_half=4*split,
                steps=steps,macro_axial_strain=axial_strain,
                energy_J=q.strain_energy_J,independent_energy_J=U,
                first_piola_xx_Pa=float(q.first_piola_Pa[0,0]),
                equivalent_axial_force_N=float(q.first_piola_Pa[0,0]*CELL_LENGTH_M**2),
                half_midpoint_bow_yz_um=bow,periodic_translation_error_m=q.periodic_translation_error_m,
                relative_macro_work_error=abs(q.macro_work_error_J)/q.strain_energy_J,
                microscopic_tangent=gate)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imperfection-study",action="store_true",
                        help="compare different stress-free references and check the tangent gate")
    parser.add_argument("--refine",action="store_true",help="also use 32 segments per half and 120 load steps")
    options=parser.parse_args()
    if options.imperfection_study:
        for amplitude in (0.,2e-6,-2e-6):
            print(json.dumps(bowed_equilibrium(amplitude,check_tangent=(amplitude>0)),allow_nan=False),flush=True)
        if options.refine:
            print(json.dumps(bowed_equilibrium(2e-6,8,120,check_tangent=True),allow_nan=False),flush=True)
        return
    if options.refine:
        parser.error("--refine requires --imperfection-study")
    for n in (4, 8):
        for strain in (-.0001, -.02):
            result, energy, changes = evaluate(strain, n)
            print(f"{n} elements/member, strain {strain:+.2%}, Pxx {result.first_piola_Pa[0, 0]:+.6g} Pa")
            print(f"  native / independent U {result.strain_energy_J:.6g} / {energy:.6g} J")
            station = result.edge_geometry[min(result.edge_geometry)]
            curvature = straight_direction_curvature(station)
            centered = changes[-1].sum()/AMPLITUDES_M[-1]**2
            print(f"  analytical / finite-difference curvature {curvature:+.6g} / {centered:+.6g} N/m")


if __name__ == "__main__":
    main()
