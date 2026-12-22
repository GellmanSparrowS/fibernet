"""Nonlinear welded-frame equilibrium under fixed electrostatic charges.

Two oppositely charged fibers share a neutral welded tie above an ideal
grounded plane. Compare frozen electric loads and a bounded outer fixed-point
iteration on actual deformed node-to-node chords. The public electrostatic
owner acts on straight chords and supplies their nodal energy gradient;
continuous screw-arc forces, moments, self interaction, contact, voltage
control and stability are not modeled. The example is synthetic.

The optional charge-profile comparison changes only the prescribed longitudinal
charge distribution, keeping each signed total fixed.
Run python -m examples.ge_charge_equilibrium [--study] [--charge-profile].
"""
import argparse
import json
import math
from numbers import Real
import numpy as np
from fibernet import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d
from fibernet.sim.electrostatics import GroundedPlanarCollector,evaluate_electrostatic_loads
from fibernet.utils.geometry import segment_distance

def run(n=4, steps=8, *, charge_bias=0.):
    if type(n) is not int or n not in (4,8,16) or type(steps) is not int or steps not in (8,16):
        raise ValueError("use 4, 8 or 16 rods per fiber and 8 or 16 load steps")
    if (isinstance(charge_bias,(bool,np.bool_)) or not isinstance(charge_bias,Real)
            or charge_bias not in (0.,.6)):
        raise ValueError("charge_bias must be 0 or 0.6")
    charge_bias=float(charge_bias)
    L=440e-6
    x=np.linspace(0,L,n+1)
    X=np.concatenate([np.c_[x,np.full(n+1,y),np.full(n+1,z)] for y,z in [(0.,58e-6),(21e-6,83e-6)]])
    radius=2.35e-6
    ends=[(i,i+1) for i in range(n)]+[(i,i+1) for i in range(n+1,2*n+1)]
    ends+=[(n//2,n+1+n//2)]
    nodes=[2**54+1+5*i for i in range(len(X))]
    ids=[2**55+1+3*i for i in range(len(ends))]
    rr=[radius]*(2*n)+[1.3e-6]
    if charge_bias:
        # Reference-bin weights preserve sign and total to roundoff for each fiber.
        t=(np.arange(n)+.5)/n
        weights=(1+charge_bias*(2*t-1))/n
        positive=(1.12e-13*weights).tolist()
        negative=(-.72e-13*weights).tolist()
    else:
        positive=[1.12e-13/n]*n
        negative=[-.72e-13/n]*n
    np.testing.assert_allclose([math.fsum(positive),math.fsum(negative)],
        [1.12e-13,-.72e-13],rtol=1e-15,atol=0.)
    charges=dict(zip(ids,positive+negative+[0.]))
    owner=dict(zip(ids,[0]*n+[1]*n+[2]))
    support=[nodes[0],nodes[n+1]]
    def graph(P):
        return StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=k,position=v.tolist()) for k,v in zip(nodes,P)],
            edges=[dict(id=k,node_i=nodes[a],node_j=nodes[b],radius=r) for k,(a,b),r in zip(ids,ends,rr)]))
    ref=graph(X)
    def field(P):
        gap=P[:,2].min()-radius
        inter=min(segment_distance(*P[[a,b,c,d]])[0]-2*radius
                  for a,b in ends[:n] for c,d in ends[n:2*n])
        if not np.isfinite([gap,inter]).all() or min(gap,inter)<10e-6:
            raise ValueError("outside bounded precontact reference")
        v=evaluate_electrostatic_loads(graph(P),charges,owner,length_unit="m",
                                       collector=GroundedPlanarCollector())
        if set(v.node_ids)!=set(nodes) or not np.isfinite(v.forces_N).all() or not np.isfinite(v.potential_J):
            raise ValueError("unresolved electric field or stable node identities")
        bind=dict(zip(v.node_ids,v.forces_N))
        return np.array([bind[k] for k in nodes]),v.potential_J,min(gap,inter),v.collector_reaction_N
    material=Material(youngs_modulus=240e6,poissons_ratio=.3)
    def response(f):
        t=solve_geometrically_exact_frame_3d(ref,length_unit="m",fixed_node_ids=support,
              forces_by_id=dict(zip(nodes,f)),material_override=material,subdivisions=1,load_steps=steps)
        if t.node_ids!=tuple(nodes):
            raise RuntimeError("unexpected stable IDs")
        return t
    f0,*_=field(X)
    frozen=response(f0)
    u=frozen.displacements_m.copy()
    for iteration in range(30):
        f,U,gap,collector=field(X+u)
        q=response(f)
        defect=np.linalg.norm(q.displacements_m-u,np.inf)
        if defect<1e-12: break
        u+=.7*(q.displacements_m-u)
    else: raise RuntimeError("outer equilibrium not resolved")
    f1,U1,gap,collector=field(X+q.displacements_m)
    np.testing.assert_allclose(f1.sum(0)+collector,0,atol=1e-16)
    mismatch=np.linalg.norm(f1-f)/np.linalg.norm(f1)
    if not np.isfinite(mismatch) or mismatch>1e-6:
        raise RuntimeError("unresolved force feedback")
    np.testing.assert_allclose(q.reaction_forces_N.sum(0)+f1.sum(0),0,atol=1e-15)
    D=np.random.default_rng(31).normal(size=X.shape)
    D[[0,n+1]]=0
    D/=np.linalg.norm(D)
    h=1e-9
    a=field(X+q.displacements_m-h*D)[1]
    b=field(X+q.displacements_m+h*D)[1]
    np.testing.assert_allclose((b-a)/(2*h),-np.sum(f1*D),rtol=1e-6,atol=1e-17)
    arc=max(np.sum(q.edge_geometry[e].deformed_segment_arc_lengths_m)/np.linalg.norm(
        (X+q.displacements_m)[b]-(X+q.displacements_m)[a])-1 for e,(a,b) in zip(ids,ends))
    result=dict(n=n,steps=steps,iterations=iteration+1,defect_pm=defect*1e12,
      min_clearance_um=gap*1e6,force_feedback_residual=mismatch,native_force_residual_N=q.force_residual_N,
      frozen_tips_z_um=(frozen.displacements_m[[n,2*n+1],2]*1e6).tolist(),
      relaxed_tips_z_um=(q.displacements_m[[n,2*n+1],2]*1e6).tolist(),
      strain_energy_J=q.strain_energy_J,electric_energy_J=U1,max_native_arc_vs_chord=arc)
    if charge_bias:
        result.update(charge_bias=charge_bias,
            total_charge_pC=[math.fsum(positive)*1e12,math.fsum(negative)*1e12],
            nodal_fiber_z_force_nN=[float(f1[:n+1,2].sum()*1e9),
                                  float(f1[n+1:,2].sum()*1e9)],
            peak_displacement_um=float(np.linalg.norm(q.displacements_m,axis=1).max()*1e6))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",action="store_true",help="also run 8 and 16 rods per fiber")
    parser.add_argument("--charge-profile",action="store_true",help="compare uniform and tip-biased charge at fixed totals")
    args=parser.parse_args()
    if args.charge_profile:
        for n in ((4,8) if args.study else (4,)):
            for bias in (0.,.6):
                result=run(n,8,charge_bias=bias)
                result["charge_bias"]=bias
                print(json.dumps(result,allow_nan=False),flush=True)
    else:
        for n,steps in (((4,8),(8,8),(8,16),(16,16)) if args.study else ((4,8),)):
            print(json.dumps(run(n,steps),allow_nan=False),flush=True)


if __name__=="__main__":
    main()
