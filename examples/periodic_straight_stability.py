"""A converged straight periodic equilibrium can have a downhill mode.

The example uses a fixed-cell admissible displacement and rotation of one
beam's interior stations. Negative analytical curvature rules out a local
minimum of this discrete energy; it does not determine continuum stability
or provide a critical-load or postbuckling solver.
The optional --imperfection-study compares different stress-free reference
shapes under the same periodic displacement. A reproducible deflected
equilibrium is not a certified stable postbuckling branch.
Requires the optional native Exudyn backend; the study also checks the
optional microscopic tangent gate. --support-study compares two equal-volume
physical weld-brace layouts. Its reference/endpoint polygon-station capsule
screen excludes same-edge and shared-weld station pairs; it is not a
native-arc, self-contact, weld, or full-path clearance certificate. The
microscopic gate is local to the fixed cell.
"""

import argparse
import importlib.util
from itertools import product
import json
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import solve_periodic_frame_response
from fibernet.utils.geometry import segment_distance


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


def make_supported_frame(split, layout):
    """Add two same-material rods at equal added nominal reference volume."""
    if layout not in ("center","spread"):
        raise ValueError("layout must be center or spread")
    parent, shifts, _=make_bowed_frame(split,2e-6)
    graph=parent.to_dict()
    nodes=graph["nodes"]
    edges=graph["edges"]
    coords={n["id"]:np.asarray(n["position"]) for n in nodes}
    b=2**54+20
    specs={"center":((b+1,b+2,(0,0,0)),(b+1,b+4,(0,0,0))),
           "spread":((2**56+split//2,b+2,(0,0,0)),
                     (2**56+100+split//2,b+4,(1,0,0)))}[layout]
    L=CELL_LENGTH_M
    lengths=[np.linalg.norm(coords[z]+L*np.asarray(j)-coords[a]) for a,z,j in specs]
    radius=RADIUS_M*np.sqrt(L/sum(lengths))
    added=[]
    def key(a,z,j):
        return min((a,z,*j),(z,a,*(-v for v in j)))
    old={key(e["node_i"],e["node_j"],shifts[e["id"]]) for e in edges}
    for i,(a,z,j) in enumerate(specs):
        k=key(a,z,j)
        if k in old:
            raise ValueError("duplicate periodic support")
        old.add(k)
        eid=2**61+i
        added.append(eid)
        edges.append(dict(id=eid,node_i=a,node_j=z,radius=float(radius)))
        shifts[eid]=j
    volume=np.pi*radius**2*sum(lengths)
    np.testing.assert_allclose(volume,np.pi*RADIUS_M**2*L,rtol=2e-15)
    return StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=edges)),shifts,added,volume


def _support_clearance(graph, shifts, added, response=None):
    """Polygon-station capsule screen for added supports at reference/endpoint.

    Compare station chords with lifted neighboring-image chords, excluding
    same-edge pairs in the zero image and whole station-segment pairs sharing
    an explicit weld. This is not native screw-arc, self-contact, near-weld,
    original-network, or full-loading-path contact certification.
    """
    cell=CELL_LENGTH_M*np.eye(3) if response is None else response.deformed_cell_m
    segments=[]
    all_points=[]
    for eid,e in graph.edges.items():
        if response is None:
            a=graph.nodes[e.node_i].position
            z=graph.nodes[e.node_j].position+cell@np.asarray(shifts[eid])
            x=np.array([a,z])
        else:
            x=response.edge_geometry[eid].centerline_nodes_relative_m
        if eid in added and np.any(np.diff(x,axis=0)@(x[-1]-x[0])<=0):
            raise ValueError("folded support station chain")
        all_points.extend(x)
        for i in range(len(x)-1):
            ids=(e.node_i if i==0 else None,e.node_j if i==len(x)-2 else None)
            segments.append((eid,e.radius,x[i],x[i+1],ids))
    # Prove that images outside the enumerated neighbors cannot be closer.
    span=np.ptp(np.linalg.solve(cell,np.asarray(all_points).T).T,axis=0).max()
    if np.linalg.svd(cell,compute_uv=False).min()*(2-span)<=2*max(e.radius for e in graph.edges.values()):
        raise ValueError("neighbor image clearance unresolved")
    gap=np.inf
    for e,r,a,b,ids in segments:
        if e not in added:
            continue
        for j in product((-1,0,1),repeat=3):
            shift=cell@np.array(j)
            for f,s,c,d,fids in segments:
                if e==f and j==(0,0,0):
                    continue
                c1,d1=c+shift,d+shift
                if any(k is not None and k==l and np.linalg.norm(x-y)<2e-9
                       for k,x in zip(ids,(a,b)) for l,y in zip(fids,(c1,d1))):
                    continue
                gap=min(gap,segment_distance(a,b,c1,d1)[0]-r-s)
    if not np.isfinite(gap):
        raise ValueError("no resolved support capsule pair")
    return float(gap)


def supported_equilibrium(layout,split=4,*,check_difference=False):
    """Check endpoint clearance and the fixed-cell microscopic tangent."""
    graph,shifts,added,Vadded=make_supported_frame(split,layout)
    L=CELL_LENGTH_M
    options=dict(length_unit="m",material_override=Material(youngs_modulus=YOUNG_PA,
                 poissons_ratio=POISSON),subdivisions=4,load_steps=96)
    def solve(Fxx,tangent=False):
        return solve_periodic_frame_response(graph,L*np.eye(3),shifts,np.diag([Fxx,1.,1.]),
                      **options,return_tangent=tangent)
    q=solve(.98)
    U=sum(_beam_energy(s.centerline_nodes_relative_m,s.station_director_matrices,
         s.initial_segment_arc_lengths_m,graph.edges[e].radius) for e,s in q.edge_geometry.items())
    np.testing.assert_allclose(U,q.strain_energy_J,rtol=2e-9)
    ref_gap=_support_clearance(graph,shifts,added)
    end_gap=_support_clearance(graph,shifts,added,q)
    # A curve with arc length ell and endpoint chord d lies within an
    # ellipse of semi-minor axis sqrt(ell**2-d**2)/2 about the chord.
    # Estimate only for enumerated nonexempt pairs, using the returned
    # numerical arc lengths. This does not include other images or restore
    # excluded self/joint pairs, nor certify a loading path.
    envelopes={}
    for e,g in q.edge_geometry.items():
        chord=np.linalg.norm(np.diff(g.centerline_nodes_relative_m,axis=0),axis=1)
        ell=g.deformed_segment_arc_lengths_m
        if np.any(ell<chord-1e-12):
            raise ValueError("unresolved station arc lengths")
        envelopes[e]=.5*float(np.max(np.sqrt(np.maximum(0.,(ell-chord)*(ell+chord)))))
    arc_estimate=end_gap-max(envelopes[e] for e in added)-max(envelopes.values())
    result=dict(layout=layout,segments_per_half=split*4,added_nominal_volume_m3=Vadded,
                reference_support_gap_m=ref_gap,endpoint_support_gap_m=end_gap,
                enumerated_nonexempt_arc_gap_lower_estimate_m=arc_estimate,
                support_screen="polygon_station_positive_gap" if min(ref_gap,end_gap)>0. else "rejected",
                energy_J=q.strain_energy_J,independent_energy_J=U,
                first_piola_xx_Pa=float(q.first_piola_Pa[0,0]),microscopic_tangent=None,
                axial_incremental_Pa=None,periodic_translation_error_m=q.periodic_translation_error_m)
    if min(ref_gap,end_gap)<=0.:
        return result
    if not all(importlib.util.find_spec(name) for name in ("jax","jaxlib")):
        result["microscopic_tangent"]="optional_provider_unavailable"
    else:
        try:
            verified=solve(.98,True)
        except ValueError as exc:
            if str(exc)!="negative or unresolved periodic micro mode":
                raise
            result["microscopic_tangent"]="negative_or_unresolved"
        else:
            np.testing.assert_allclose(verified.strain_energy_J,q.strain_energy_J,rtol=2e-9)
            result.update(microscopic_tangent="returned",axial_incremental_Pa=float(verified.tangent_Pa[0,0]))
    if check_difference:
        h=1e-5
        lo,hi=solve(.98-h),solve(.98+h)
        fd=(hi.strain_energy_J-lo.strain_energy_J)/(2*h*L**3)
        dt=(hi.first_piola_Pa[0,0]-lo.first_piola_Pa[0,0])/(2*h)
        np.testing.assert_allclose(fd,q.first_piola_Pa[0,0],rtol=1e-6)
        if result["axial_incremental_Pa"] is not None:
            np.testing.assert_allclose(dt,result["axial_incremental_Pa"],rtol=1e-4)
        result.update(energy_gradient_Pa=float(fd),incremental_difference_Pa=float(dt))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--imperfection-study",action="store_true",
                        help="compare different stress-free references and check the tangent gate")
    group.add_argument("--support-study",action="store_true",help="compare equal-volume physical bracing layouts")
    parser.add_argument("--refine",action="store_true",help="also compare the finer spatial discretization")
    options=parser.parse_args()
    if options.imperfection_study:
        for amplitude in (0.,2e-6,-2e-6):
            print(json.dumps(bowed_equilibrium(amplitude,check_tangent=(amplitude>0)),allow_nan=False),flush=True)
        if options.refine:
            print(json.dumps(bowed_equilibrium(2e-6,8,120,check_tangent=True),allow_nan=False),flush=True)
        return
    if options.support_study:
        for split in ((4,8) if options.refine else (4,)):
            for layout in ("center","spread"):
                print(json.dumps(supported_equilibrium(layout,split,check_difference=True),allow_nan=False),flush=True)
        return
    if options.refine:
        parser.error("--refine requires a study")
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
