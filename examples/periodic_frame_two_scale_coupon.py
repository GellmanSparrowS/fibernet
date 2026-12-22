"""Transfer the full periodic beam tensor to finite Tet4 plate coupons.

Run python -m examples.periodic_frame_two_scale_coupon [--study].
One repeated tile and two load directions, not universal convergence.
The beam fixes plate microrotations; the continuum has no independent
rotation DOF. Both prescribe rigid plate translations and leave sides free.
"""
import argparse
from itertools import product
from fibernet.core.material import Material
import json,time
import numpy as np
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.homogenization import homogenize_periodic_frame

from .periodic_frame_boundary_comparison import AMP_MM, E_PA, make_cell

def compare(n=2, seed=6331):
 if type(n) is not int or n not in (2,3,4):
  raise ValueError("n must be 2, 3 or 4")
 if type(seed) is not int or not 0<=seed<2**32:
  raise ValueError("seed must be an unsigned 32-bit integer")
 def require(ok,message):
  if not ok: raise ValueError(message)
 t=time.monotonic()
 field=np.random.default_rng(seed).normal(size=(2,2,2,3))
 field-=field.mean(axis=(0,1,2))
 field*=AMP_MM/np.sqrt(np.mean(np.sum(field**2,axis=-1)))
 source,source_shifts,source_mats,_,_=make_cell(1,field)
 h=homogenize_periodic_frame(source,[1]*3,source_shifts,length_unit='mm',material_override=source_mats)
 field=np.tile(field,(n,n,n,1))
 G, shifts, mats, edges, vol=make_cell(n,field)
 full=homogenize_periodic_frame(G,[n]*3,shifts,length_unit='mm',material_override=mats)
 np.testing.assert_allclose(h.stiffness,full.stiffness,rtol=1e-7,atol=1e-7)
 coords=[np.asarray(node.position) for node in G.nodes.values()]
 rows={int(i):k for k,i in enumerate(G.nodes)}
 require(set(rows)=={int(vertex) for edge in edges for vertex in (edge["node_i"],edge["node_j"])}
         and set(G.edges)==set(shifts),"stable node or rod identities changed")
 segments,radii,materials,inventory=[],[],[],[0.,0.]
 for e in edges:
  i,j=rows[e['node_i']],rows[e['node_j']]
  shift=np.array(shifts[e['id']]); axis=np.flatnonzero(shift)
  parts=[(i,j)]
  D=coords[j]+n*shift-coords[i]
  if len(axis):
   a=axis[0]; lam=(n-coords[i][a])/D[a]
   require(0.<lam<1.,"wrapping segment did not straddle its face")
   hi=coords[i]+lam*D; hi[a]=n
   lo=hi-n*shift
   np.testing.assert_allclose(hi-lo,n*shift,rtol=0,atol=1e-15)
   require(lo[a]==0. and hi[a]==n,"cut pair is not on the matching faces")
   require(all(0.<hi[b]<n for b in range(3) if b!=a),"unexpected multi-face crossing")
   k=len(coords)
   coords.extend((hi,lo))
   parts=[(i,k),(k+1,j)]
  length=sum(np.linalg.norm(coords[v]-coords[u]) for u,v in parts)
  np.testing.assert_allclose(length,np.linalg.norm(D),rtol=1e-13,atol=0)
  segments.extend(parts); radii.extend([e['radius']]*len(parts))
  material=mats[e['id']]; materials.extend([material]*len(parts))
  inventory[int(material.youngs_modulus==E_PA[1])]+=np.pi*e['radius']**2*length
 np.testing.assert_allclose(inventory,vol,rtol=1e-12,atol=0)
 X=np.array(coords)*1e-3; V=(n*1e-3)**3; edge_array=np.array(segments).T
 strain=1e-3; stroke=strain*n*1e-3
 lo=np.flatnonzero(X[:,0]==0.)
 hi=np.flatnonzero(X[:,0]==n*1e-3)
 report={}
 for axis,name in enumerate(("axial","transverse")):
  beam=BeamFrameFEM(E_PA[0],.29)
  q=beam.solve_3d(edge_array,X,np.array(radii)*1e-3,edge_materials=materials,
       fixed_nodes=lo.tolist(),prescribed_disp={int(i):[*(np.eye(3)[axis]*stroke),0,0,0] for i in hi},damping=0.)
  f=float(q['reactions'][hi,axis].sum()); rb=q['reactions']
  w=float(.5*q['u'].ravel()@(q['K']@q['u'].ravel()))
  np.testing.assert_allclose(w,.5*stroke*f,rtol=1e-7,atol=0.)
  np.testing.assert_allclose(rb[:,:3].sum(axis=0),0.,rtol=0,atol=1e-7*abs(f))
  interior=np.setdiff1d(np.arange(len(X)),np.r_[lo,hi])
  np.testing.assert_allclose(rb[interior,:3],0.,rtol=0,atol=1e-7*abs(f))
  np.testing.assert_allclose(rb[interior,3:],0.,rtol=0,atol=1e-7*abs(f)*n*1e-3)
  from fibernet.io.tet4_meshio import Tet4Bundle
  from fibernet.sim.tet4 import solve_static_tet4
  tensor=np.asarray(h.stiffness)
  material=Material(youngs_modulus=E_PA[0],poissons_ratio=.29,stiffness_tensor=tensor)
  records=[]
  for res in (3,6):
   dims=(res+1,)*3
   points=np.array(list(product(range(res+1),repeat=3)))*n/res
   from itertools import permutations
   pattern=[np.vstack((np.zeros(3,int),np.cumsum(np.eye(3,dtype=int)[list(p)],axis=0)))
            for p in permutations(range(3))]
   rows=np.array([np.ravel_multi_index((a+v).T,dims) for a in np.ndindex((res,)*3) for v in pattern])
   ids=np.arange(len(points))
   left=ids[points[:,0]==0.]
   right=ids[points[:,0]==n]
   z=Tet4Bundle(points,rows,ids,np.arange(len(rows)),np.ones(len(rows),int),
                {1:dict(young_modulus_pa=E_PA[0],poisson_ratio=.29)},'mm')
   c=solve_static_tet4(z,forces_by_id={},fixed_dofs_by_id={int(i):('x','y','z') for i in left},
       prescribed_displacements_m_by_id={int(i):dict(zip('xyz',np.eye(3)[axis]*stroke)) for i in right},
       material_override=material)
   force=float(c.reaction_N[right,axis].sum())
   np.testing.assert_allclose(c.strain_energy_J,.5*stroke*force,rtol=1e-7,atol=0.)
   np.testing.assert_allclose(c.reaction_N.sum(axis=0),0.,rtol=0,atol=1e-7*abs(force))
   interior=np.setdiff1d(ids,np.r_[left,right])
   np.testing.assert_allclose(c.reaction_N[interior],0.,rtol=0,atol=1e-7*abs(force))
   records.append(dict(cells=len(rows),force_N=force,energy_J=c.strain_energy_J))
  report[name]=dict(beam_N=f,beam_energy_J=w,continuum=records,
                    fine_relative_force_difference=records[-1]["force_N"]/f-1)
 return dict(n=n,seed=seed,beam_nodes=len(X),beam_rods=len(segments),
             volume_m3=V,stroke_m=stroke,modes=report,
             periodic_stiffness_Pa=h.stiffness.tolist(),seconds=time.monotonic()-t)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",action="store_true")
    args=parser.parse_args()
    design=[(n,6331) for n in ((2,3,4) if args.study else (2,))]
    for n,seed in design:
        print(json.dumps(compare(n,seed),sort_keys=True))


if __name__=="__main__":
    main()
