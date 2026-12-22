"""One-way periodic finite-strain mechanics to geometric electrical transport.

Run with python -m examples.periodic_ge_strain_electrical [--subdivisions 8].
Native screw-arc lengths set caller-supplied conductances. The original
straight graph supplies only stable quotient identities, incidences and lifts;
the deformed cell is shared by the affine and relaxed comparisons; its units
are declared independently of the unused representative coordinates. Intrinsic
resistivity is fixed; the volume law is a per-rod section assumption, not
intrinsic piezoresistance or an electrical force feedback model.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from fibernet import StructureGraph
from fibernet.sim.homogenization import solve_periodic_frame_response
from fibernet.sim.linear_transport import solve_periodic_linear_transport
from .periodic_frame_boundary_comparison import AMP_MM,make_cell

rng=np.random.default_rng(6331)
field=rng.normal(size=(2,2,2,3))
field-=field.mean(axis=(0,1,2))
field*=AMP_MM/np.sqrt(np.mean(np.sum(field**2,axis=-1)))
graph,shifts,mats,_,_=make_cell(1,field)
ids=list(graph.edges); nid=list(sorted(graph.nodes)); rows={k:i for i,k in enumerate(nid)}
ends=[(graph.edges[k].node_i,graph.edges[k].node_j) for k in ids]
X={k:graph.nodes[k].position*1e-3 for k in nid}
ar=np.array([np.pi*(graph.edges[k].radius*1e-3)**2 for k in ids])
shift=np.array([shifts[k] for k in ids])
D=np.array([X[b]-X[a] for a,b in ends])+1e-3*shift
length=np.linalg.norm(D,axis=1)
rho=np.where(np.arange(len(ids))%2,9e-6,4e-6)
B=np.zeros((len(ids),len(nid)))
for i,(a,b) in enumerate(ends): B[i,rows[a]],B[i,rows[b]]=-1,1
field_V_m=np.array([800.,-120.,100.])
rotation=Rotation.from_rotvec([.21,-.15,.07]).as_matrix()

def electrical(A,arcs,vol):
    g=(ar*length/arcs if vol else ar)/(rho*arcs)
    base=solve_periodic_linear_transport(graph,A,shifts,dict(zip(ids,g)),length_unit='m')
    Y=B[:,1:]
    u=np.linalg.solve(Y.T@(g[:,None]*Y),Y.T@(g[:,None]*shift))
    rates=g[:,None]*(shift-Y@u)
    np.testing.assert_allclose(rates,base.edge_current_A_per_lattice_V,atol=2e-13)
    np.testing.assert_allclose(B.T@rates,0.,atol=2e-13)
    d=A.T@field_V_m
    J=float(np.sum((rates@d)**2/g))
    np.testing.assert_allclose(J,d@base.lattice_conductance_S@d,rtol=1e-12)
    np.testing.assert_allclose(J,np.linalg.det(A)*field_V_m@base.conductivity_S_per_m@field_V_m,rtol=1e-12)
    z=np.array([[(i+1)%3-1,i%2,(i+2)%4-2] for i in range(len(nid))])
    rebased=shift+np.array([z[rows[a]]-z[rows[b]] for a,b in ends])
    transformed=StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=k,position=(rotation@(X[k]+A@z[rows[k]])).tolist()) for k in nid],
        edges=[dict(id=k,node_i=a,node_j=b,radius=graph.edges[k].radius*1e-3)
               for k,(a,b) in zip(ids,ends)]))
    alt=solve_periodic_linear_transport(transformed,rotation@A,dict(zip(ids,map(tuple,rebased))),dict(zip(ids,g)),length_unit='m')
    np.testing.assert_allclose(alt.edge_current_A_per_lattice_V,rates,atol=2e-13)
    np.testing.assert_allclose(alt.conductivity_S_per_m,rotation@base.conductivity_S_per_m@rotation.T,atol=2e-10)
    return base.conductivity_S_per_m,J,rates@d

def run(subdivisions=4):
    if type(subdivisions) is not int or subdivisions not in (4,8):
        raise ValueError("subdivisions must be 4 or 8")
    result=[]
    for label,j in (("axial",0),("shear",1)):
        F=np.eye(3);F[0,j]+=.03
        affine=np.linalg.norm(D@F.T,axis=1)
        q=solve_periodic_frame_response(graph,np.eye(3),shifts,F,length_unit='mm',material_override=mats,subdivisions=subdivisions,load_steps=32)
        actual=np.array([q.edge_geometry[k].deformed_segment_arc_lengths_m.sum() for k in ids])
        ref=np.array([q.edge_geometry[k].initial_segment_arc_lengths_m.sum() for k in ids])
        np.testing.assert_allclose(ref,length,rtol=1e-12)
        chords=np.array([np.linalg.norm(np.diff(q.edge_geometry[k].centerline_nodes_relative_m,axis=0),axis=1).sum() for k in ids])
        if np.min(actual-chords)<-1e-14:
            raise ValueError("native arcs shorter than polygon")
        for vol in (False,True):
            baseline,_,_=electrical(np.eye(3)*1e-3,length,vol)
            ka,ja,ia=electrical(q.deformed_cell_m,affine,vol)
            kr,jr,ir=electrical(q.deformed_cell_m,actual,vol)
            result.append(dict(mode=label,subdivisions=subdivisions,volume=vol,work_rel=q.macro_work_error_J/q.strain_energy_J,
              reference_sigma_xx=baseline[0,0],affine_xx=ka[0,0],relaxed_xx=kr[0,0],
              affine_xy=ka[0,1],relaxed_xy=kr[0,1],max_arc_vs_poly_pct=max(100*(actual/chords-1)),
              tensor_relaxed_vs_affine_pct=100*np.linalg.norm(kr-ka)/np.linalg.norm(ka),
              peak_current_shift_pct=100*max(abs(ir-ia))/max(abs(ia)),
              fixed_world_power_change_pct=100*(jr/ja-1)))
    return result


def main():
    import argparse
    from contextlib import redirect_stdout
    import sys
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdivisions",type=int,choices=(4,8),default=4)
    options=parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            rows=run(options.subdivisions)
    except ImportError as exc:
        if "optional exudyn extra" not in str(exc) and "requires Exudyn 1.14.6" not in str(exc):
            raise
        print(json.dumps(dict(skipped=str(exc))))
        return
    for row in rows:
        print(json.dumps(row,allow_nan=False))


if __name__=="__main__":
    main()
