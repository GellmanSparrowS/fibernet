"""Compare a spatial beam frame with its fused round-rod solid.

Run from the checkout with Netgen OCC and the FiberNet solid-iterative extra:
  python -m examples.beam_vs_fused_solid
Add --refine for the independent NGSolve P1 check on a subdivided mesh.

Centerlines, nominal radii, material and axial stroke match. Actual solid
volume and grip kinematics do not: the solid has synthetic spherical junction solids
and displaced planar caps. The junctions are geometry, not a weld material law. The beam has rotationally clamped end nodes.
Differences are fixture-specific, not weld-only or convergence estimates.
"""
import argparse
import json
import sys
from contextlib import redirect_stdout
import numpy as np
P=np.array([[0,0,0],[3,0,0],[9,2,1],[9,-1.5,2],[9,-.5,-2],[15,0,0],[18,0,0]],float)
E=np.array([(0,1),(1,2),(1,3),(1,4),(2,5),(3,5),(4,5),(5,6)])
mod=2e9; nu=.3; d=1.8e-6
def run(radii, *, refine=False, output=None):
    from netgen.occ import Cylinder, Sphere, Pnt, Dir, OCCGeometry
    from fibernet.ml.beam_frame_fem import BeamFrameFEM
    from fibernet.io.tet4_meshio import Tet4Bundle
    from fibernet.sim.tet4 import solve_static_tet4

    for r in radii:
     b=BeamFrameFEM(mod,nu).solve_3d(E.T,P*1e-3,np.full(len(E),r*1e-3),fixed_nodes=[0],prescribed_disp={6:[d,0,0,0,0,0]},damping=0.)
     force=b['reactions'][6,0]; u=b['u'].ravel()
     w=.5*u@(b['K']@u)
     assert np.isclose(w,.5*force*d,rtol=1e-9,atol=0.)
     print(json.dumps(dict(kind='beam',radius_mm=r,force_N=force,stroke_m=d,energy_J=w)),file=output,flush=True)
     parts=[]
     for i,j in E:
      dr=P[j]-P[i]
      parts.append(Cylinder(Pnt(*P[i]),Dir(*dr),r,np.linalg.norm(dr)))
     parts.extend(Sphere(Pnt(*p),r) for p in P[1:-1])
     solid=parts[0]
     for part in parts[1:]: solid=solid+part
     for face in solid.faces:
      if abs(face.center.x)<1e-8: face.name='left'
      if abs(face.center.x-18)<1e-8: face.name='right'
     geo=OCCGeometry(solid)
     for fac in ((1.5,.75) if refine else (1.5,)):
      m=geo.GenerateMesh(maxh=r*1.5)
      if fac < 1.: m.Refine()
      xyz=np.array([tuple(p.p) for p in m.Points()])
      tet=np.array([[v.nr-1 for v in e.vertices] for e in m.Elements3D()])
      id=np.arange(len(xyz))
      l=id[np.isclose(xyz[:,0],0,atol=1e-8)]
      h=id[np.isclose(xyz[:,0],18,atol=1e-8)]
      z=Tet4Bundle(xyz,tet,id,np.arange(len(tet)),np.ones(len(tet),int),{1:dict(young_modulus_pa=mod,poisson_ratio=nu)},'mm')
      assert len(l)>0 and len(h)>0
      if fac == 1.5:
       q=solve_static_tet4(z,forces_by_id={},fixed_dofs_by_id={int(i):('x','y','z') for i in l},
           prescribed_displacements_m_by_id={int(i):dict(x=d,y=0.,z=0.) for i in h},solver="amg-cg")
       f=q.reaction_N[h,0].sum()
       w=q.strain_energy_J
       assert f>0 and np.isclose(w,.5*f*d,rtol=1e-7,atol=0.)
       assert np.linalg.norm(q.reaction_N.sum(axis=0))<1e-6*abs(f)
       print(json.dumps(dict(kind="solid",solver="fibernet-amg-cg",radius_mm=r,
           nodes=len(xyz),tet=len(tet),force_N=f,stroke_m=d,energy_J=w,force_ratio=f/force)),file=output,flush=True)
       continue
      import ngsolve as ng
      nm=ng.Mesh(m)
      V=ng.VectorH1(nm,order=1,dirichlet="left|right")
      assert list(nm.GetBoundaries()).count("left")==1 and list(nm.GetBoundaries()).count("right")==1
      u,v=V.TnT()
      eps=lambda v:ng.Sym(ng.Grad(v))
      mu=mod/(2*(1+nu)); lam=mod*nu/((1+nu)*(1-2*nu))
      # CAD geometry in mm; use N/mm² and imposed displacement in mm.
      A=ng.BilinearForm(V)
      A+=(2e-6*mu*ng.InnerProduct(eps(u),eps(v))+1e-6*lam*ng.div(u)*ng.div(v))*ng.dx
      A.Assemble()
      field=ng.GridFunction(V)
      field.Set(ng.CoefficientFunction((d*1e3,0,0)),definedon=nm.Boundaries("right"))
      inv=A.mat.Inverse(V.FreeDofs(),inverse="umfpack")
      field.vec.data-=inv*(A.mat*field.vec)
      residual=field.vec.CreateVector(); residual.data=A.mat*field.vec
      def reaction(side):
       v=ng.GridFunction(V); v.Set(ng.CoefficientFunction((1,0,0)),definedon=nm.Boundaries(side))
       return ng.InnerProduct(v.vec,residual).real
      f=reaction("right"); left=reaction("left")
      w=ng.InnerProduct(field.vec,residual).real*.5e-3
      assert np.isclose(w,.5*f*d,rtol=1e-7,atol=0.)
      assert abs(left+f)<1e-6*abs(f)
      assert np.linalg.norm(residual.FV().NumPy()[np.array(list(V.FreeDofs()),bool)])<1e-6*abs(f)
      print(json.dumps(dict(kind='solid',solver='ngsolve-p1-refined',radius_mm=r,nodes=len(xyz),tet=len(tet),force_N=f,stroke_m=d,energy_J=w,force_ratio=f/force,left_N=left)),file=output,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius-mm",type=float,choices=(.35,.60),action="append")
    parser.add_argument("--refine",action="store_true")
    args=parser.parse_args()
    # Provider imports and solves can print informational banners.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        run(args.radius_mm or (.35,.60),refine=args.refine,output=output)


if __name__=="__main__":
    main()
