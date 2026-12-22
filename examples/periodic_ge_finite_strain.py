"""Track two finite-strain paths on a synthetic 3D welded periodic frame.

Run: python -m examples.periodic_ge_finite_strain [--study]
Requires the supported optional Exudyn backend. The fixed random seed gives
a two-phase, winding network of straight rods on bent paths. Readouts are
first Piola stress conjugate to the imposed F and energy per reference volume.
Default is a four-subdivision run; the study checks 2/4/8, uses 48 load steps
and audits a superposed rigid rotation. --targeted-refinement separately
splits either in-plane rod family within the native 256-element bound.
This is local refinement, not a global convergence demonstration; these
are path solutions, not stability, postbuckling or convergence estimates.
"""
import argparse
from contextlib import redirect_stdout
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_frame, solve_periodic_frame_response
from .periodic_frame_boundary_comparison import AMP_MM, make_cell


def _model():
    field = np.random.default_rng(6331).normal(size=(2,2,2,3))
    field -= field.mean(axis=(0,1,2))
    field *= AMP_MM / np.sqrt(np.mean(np.sum(field**2,axis=-1)))
    return make_cell(1,field)


def run(study=False):
    graph, shifts, materials, _, _ = _model()
    cell = np.eye(3)
    options = dict(length_unit="mm",material_override=materials)
    refs = [homogenize_periodic_frame(graph,cell,shifts,beam_model=kind,**options)
            for kind in ("euler_bernoulli","timoshenko")]
    assert_order = ("xx","yy","zz","yz","xz","xy")
    if any(tuple(q.voigt_order)!=assert_order for q in refs):
        raise ValueError("unexpected engineering-Voigt basis")
    modes = [("axial",0,0,0),("simple_shear",0,1,5)]
    steps = 48 if study else 16
    rows = []
    for name,i,j,voigt in modes:
        H = np.zeros((3,3)); H[i,j] = 1.
        eb, timo = (float(q.stiffness[voigt,voigt]) for q in refs)
        for sd in ((2,4,8) if study else (4,)):
            def ge(F):
                return solve_periodic_frame_response(graph,cell,shifts,F,subdivisions=sd,
                                                     load_steps=steps,**options)
            def stress(q):
                return float(q.first_piola_Pa[i,j])
            delta = 3e-5
            tangent = (stress(ge(np.eye(3)+delta*H))-stress(ge(np.eye(3)-delta*H)))/(2*delta)
            for eps in ((.0001,.002,.01,.03) if study and sd==8 else (.03,)):
                F = np.eye(3)+eps*H
                q = ge(F)
                S = stress(q); V=q.reference_volume_m3
                row=dict(mode=name,subdivisions=sd,strain=eps,load_steps=steps,EB_Pa=eb,
                         Timoshenko_Pa=timo,centered_tangent_Pa=tangent,
                         secant_Pa=S/eps,secant_vs_tangent=S/(eps*tangent)-1,
                         energy_density_J_m3=q.strain_energy_J/V,
                         EB_energy_density_J_m3=.5*eb*eps**2,
                         angular_balance_Pa=q.periodic_angular_balance_residual_Pa,
                         work_relative=q.macro_work_error_J/q.strain_energy_J,
                         translation_error_m=q.periodic_translation_error_m,
                         rotation_error=q.periodic_rotation_error)
                if study and sd==8 and eps==.01:
                    Q=Rotation.from_rotvec([.05,-.035,.024]).as_matrix()
                    rotated=ge(Q@F)
                    np.testing.assert_allclose(rotated.strain_energy_J,q.strain_energy_J,
                                               rtol=1e-8,atol=0.)
                    covariance = np.linalg.norm(rotated.first_piola_Pa-Q@q.first_piola_Pa)
                    covariance /= np.linalg.norm(q.first_piola_Pa)
                    if covariance > 1e-8:
                        raise ValueError("rotated Piola work failed covariance")
                    h=2e-6
                    work=(ge(F+h*H).strain_energy_J-ge(F-h*H).strain_energy_J)/(2*h*V)
                    np.testing.assert_allclose(work,S,rtol=1e-7,atol=0.)
                    row.update(rotation_covariance_relative=covariance,
                               independent_work_relative=work/S-1.)
                rows.append(row)
    return rows


def _split_family(base,base_shift,base_mat,raw,dim):
 pts={int(i):np.asarray(q.position) for i,q in base.nodes.items()}
 edges=[];sh={}; mat={};volume=0.; parent=0.
 for e in raw:
  key=e['id']; i,j=e['node_i'],e['node_j']; r=e['radius']
  S=np.array(base_shift[key]); D=pts[j]+S-pts[i]; L=np.linalg.norm(D)
  parent+=np.pi*r*r*L
  terms=[(key,i,j,S)]
  if np.argmax(abs(D))==dim:
   mid=pts[i]+D/2
   image=np.floor(mid).astype(int)
   node=2**56+key-2**55; new=2**57+key-2**55
   pts[node]=mid-image
   terms=[(key,i,node,image),(new,node,j,S-image)]
   np.testing.assert_array_equal(sum((g for _,_,_,g in terms)),S)
  for eid,u,v,s in terms:
   d=pts[v]+s-pts[u]
   np.testing.assert_allclose(d,D/len(terms),rtol=1e-13,atol=1e-15)
   volume+=np.pi*r*r*np.linalg.norm(d)
   edges.append(dict(id=eid,node_i=u,node_j=v,radius=r));sh[eid]=tuple(map(int,s));mat[eid]=base_mat[key]
 np.testing.assert_allclose(volume,parent,rtol=1e-13)
 if len(edges)!=32: raise ValueError("targeted refinement needs exactly 32 rods")
 graph=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=x.tolist()) for i,x in pts.items()],edges=edges))
 if len(graph.edges)!=32: raise ValueError("split rods did not retain their identities")
 return graph,sh,mat


def targeted_refinement():
    base, shifts, materials, edges, _ = _model()
    H=np.zeros((3,3)); H[0,1]=1.
    cell=np.eye(3); delta=3e-5; eps=.03
    F=cell+eps*H
    before=homogenize_periodic_frame(base,cell,shifts,length_unit="mm",
                                        material_override=materials)
    Q=Rotation.from_rotvec([.05,-.035,.024]).as_matrix()
    rows=[]
    for family in (None,1,0):
        g,s,m=(base,shifts,materials) if family is None else _split_family(base,shifts,materials,edges,family)
        after=homogenize_periodic_frame(g,cell,s,length_unit="mm",material_override=m)
        np.testing.assert_allclose(after.stiffness,before.stiffness,rtol=1e-7,atol=1e-7)
        def ge(F):
            return solve_periodic_frame_response(g,cell,s,F,length_unit="mm",
                  material_override=m,subdivisions=8,load_steps=48)
        P=ge(cell+delta*H).first_piola_Pa[0,1]
        N=ge(cell-delta*H).first_piola_Pa[0,1]
        tangent=float((P-N)/(2*delta))
        q=ge(F); S=float(q.first_piola_Pa[0,1])
        row=dict(mode="targeted_shear",split_family_axis=family,
                 elements=8*len(g.edges),centered_tangent_Pa=tangent,
                 secant_Pa=S/eps,secant_vs_tangent=S/(eps*tangent)-1.,
                 work_relative=q.macro_work_error_J/q.strain_energy_J,
                 angular_balance_Pa=q.periodic_angular_balance_residual_Pa)
        if family is not None:
            h=2e-6
            work=(ge(F+h*H).strain_energy_J-ge(F-h*H).strain_energy_J)/(2*h*q.reference_volume_m3)
            np.testing.assert_allclose(work,S,rtol=1e-7,atol=0.)
            rot=ge(Q@F)
            np.testing.assert_allclose(rot.strain_energy_J,q.strain_energy_J,rtol=1e-8,atol=0.)
            error=np.linalg.norm(rot.first_piola_Pa-Q@q.first_piola_Pa)/np.linalg.norm(q.first_piola_Pa)
            if error>1e-8: raise ValueError("rotation covariance failed")
            row.update(independent_work_relative=work/S-1.,rotation_covariance_relative=error)
        rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",action="store_true")
    parser.add_argument("--targeted-refinement",action="store_true")
    args=parser.parse_args()
    with redirect_stdout(sys.stderr):
        rows=run(args.study)
        if args.targeted_refinement:
            rows.extend(targeted_refinement())
    for row in rows:
        print(json.dumps(row,sort_keys=True))


if __name__=="__main__":
    main()
