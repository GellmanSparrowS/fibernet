"""Synthetic micro-to-macro tensor transfer and elasticity patch tests."""
from collections import Counter
from itertools import combinations, permutations, product
import unittest
import importlib.util
import numpy as np
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.homogenization import homogenize_periodic_frame
from fibernet.sim.tet4 import (solve_static_tet4, Tet4StaticResult,
                               Tet4HomogeneousTensorResult,
                               static_tet4_strain_energy_by_material)

IDS=np.arange(8,dtype=np.uint64)+(2**53+17)
PTS=np.array(list(product(range(2),repeat=3)),float)
INDEX={tuple(x):i for i,x in enumerate(PTS)}
CELLS=[]
for ordering in permutations(range(3)):
    x=np.zeros(3,int);v=[0]
    for a in ordering:x[a]=1;v.append(INDEX[tuple(x)])
    CELLS.append(v)
CELLS=np.asarray(CELLS)
MAT={7:{'young_modulus_pa':2000.,'poisson_ratio':.32}}
def bundle(p=PTS,t=CELLS,unit='m'):
    return Tet4Bundle(p,t,IDS[:len(p)],np.arange(len(t),dtype=np.uint64),np.full(len(t),7,dtype=np.uint64),MAT,unit)
def tensor(v,scale):
    x,y,z,yz,xz,xy=v
    return np.array([[x,scale*xy,scale*xz],[scale*xy,y,scale*yz],[scale*xz,scale*yz,z]])
def effective_frame_tensor():
    g=StructureGraph(dimension=3,tolerance=1e-12);root=g.add_node((0,0,0));sh={}
    for axis in np.eye(3):
        mid=g.add_node(.5*axis);g.add_edge(root,mid,radius=.01)
        k=g.add_edge(mid,root,radius=.01,allow_parallel=True);sh[k]=tuple(axis.astype(int))
    return homogenize_periodic_frame(g,[1,1,1],sh,length_unit="m",material_override=Material(youngs_modulus=1e9,poissons_ratio=.3)).stiffness
def exact_face_forces(stress):
    boundary=Counter(tuple(sorted(f)) for t in CELLS for f in combinations(t,3))
    f=np.zeros((8,3))
    for face,count in boundary.items():
        if count!=1:continue
        ix=list(face);v=PTS[ix];area_vec=np.cross(v[1]-v[0],v[2]-v[0])/2
        if area_vec@(v.mean(axis=0)-.5)<0:area_vec=-area_vec
        f[ix]+=(stress@area_vec)/3
    return f

class TestHomogeneousTensor(unittest.TestCase):
    def test_periodic_frame_to_tet4_affine_and_traction(self):
        C=effective_frame_tensor();m=Material(stiffness_tensor=C)
        eps=np.array([.007,-.003,.014,.012,-.016,.022]);strain=tensor(eps,.5);stress=tensor(C@eps,1)
        u=PTS@strain.T;expected=.5*eps@C@eps
        allfix={int(i):dict(zip("xyz",v)) for i,v in zip(IDS,u)}
        r=solve_static_tet4(bundle(),forces_by_id={},fixed_dofs_by_id={},prescribed_displacements_m_by_id=allfix,material_override=m,return_cell_fields=True)
        self.assertIsInstance(r,Tet4HomogeneousTensorResult);self.assertIsInstance(r,Tet4StaticResult)
        np.testing.assert_array_equal(r.stiffness_tensor_Pa,C)
        self.assertEqual(r.stiffness_voigt_order,("xx","yy","zz","yz","xz","xy"))
        with self.assertRaises(ValueError):r.stiffness_tensor_Pa.setflags(write=True)
        np.testing.assert_allclose(r.cell_fields.stress_Pa,np.broadcast_to(stress,(6,3,3)),rtol=1e-10,atol=1e-9)
        self.assertAlmostEqual(r.strain_energy_J/expected,1.,places=10)
        self.assertAlmostEqual(static_tet4_strain_energy_by_material(r)[7]/expected,1.,places=10)
        loads=exact_face_forces(stress);gauges={0:'xyz',INDEX[(1,0,0)]:'yz',INDEX[(0,1,0)]:'z'}
        fixed={int(IDS[i]):{d:u[i,'xyz'.index(d)] for d in ds} for i,ds in gauges.items()}
        out=solve_static_tet4(bundle(1000*PTS,unit="mm"),forces_by_id=dict(zip(map(int,IDS),loads)),fixed_dofs_by_id={},prescribed_displacements_m_by_id=fixed,material_override=m,return_cell_fields=True)
        np.testing.assert_allclose(out.displacement_m,u,rtol=1e-9,atol=1e-11)
        np.testing.assert_allclose(out.cell_fields.stress_Pa,np.broadcast_to(stress,(6,3,3)),rtol=1e-8,atol=1e-9)
        self.assertAlmostEqual(out.strain_energy_J/expected,1.,places=9)
        try:import pyamg
        except ImportError:return
        it=solve_static_tet4(bundle(1000*PTS,unit="mm"),forces_by_id=dict(zip(map(int,IDS),loads)),fixed_dofs_by_id={},prescribed_displacements_m_by_id=fixed,material_override=m,return_cell_fields=True,solver="amg-cg")
        np.testing.assert_allclose(it.displacement_m,u,rtol=1e-9,atol=1e-11)
        np.testing.assert_allclose(it.cell_fields.stress_Pa,np.broadcast_to(stress,(6,3,3)),rtol=1e-8,atol=1e-9)
        self.assertAlmostEqual(it.strain_energy_J/expected,1.,places=9)
    def test_arbitrary_spd_pointload_independent_dense(self):
        rng=np.random.default_rng(81);a=rng.standard_normal((6,6));C=(a.T@a+np.diag([2.,3,4,5,6,7]))*500.
        m=Material(stiffness_tensor=C);p=np.vstack([np.zeros(3),np.eye(3)]);b=bundle(p,np.array([[0,1,2,3]]))
        grads=np.linalg.inv(np.c_[np.ones(4),p])[1:,:].T;B=np.zeros((6,12))
        for i in range(4):
            for j in range(3):
                G=np.outer(np.eye(3)[j],grads[i]);S=G+G.T
                B[:,3*i+j]=[G[0,0],G[1,1],G[2,2],S[1,2],S[0,2],S[0,1]]
        load=np.zeros(12);load[-2]=.77
        forces={int(IDS[3]):load[-3:]};held={int(IDS[i]):tuple(v) for i,v in {0:"xyz",1:"yz",2:"z"}.items()}
        free=[3,6,7,9,10,11];K=B.T@C@B/6;u=np.zeros(12);u[free]=np.linalg.solve(K[np.ix_(free,free)],load[free])
        out=solve_static_tet4(b,forces_by_id=forces,fixed_dofs_by_id=held,material_override=m,return_cell_fields=True)
        np.testing.assert_allclose(out.displacement_m.ravel(),u,rtol=1e-9,atol=1e-12)
        iso=solve_static_tet4(b,forces_by_id=forces,fixed_dofs_by_id=held)
        self.assertEqual(type(iso),Tet4StaticResult)
        for bad in (np.zeros((6,6)),np.diag([1.]*5+[-1]),C+np.triu(np.ones((6,6)),1),np.diag([1.]*5+[1e-11])):
            with self.assertRaises(ValueError):solve_static_tet4(b,forces_by_id=forces,fixed_dofs_by_id=held,material_override=Material(stiffness_tensor=bad))
        try:import pyamg
        except ImportError:return
        iterative=solve_static_tet4(b,forces_by_id=forces,fixed_dofs_by_id=held,material_override=m,solver="amg-cg",return_cell_fields=True)
        np.testing.assert_allclose(iterative.displacement_m,out.displacement_m,rtol=1e-9,atol=1e-12)
        np.testing.assert_allclose(iterative.strain_energy_J,out.strain_energy_J,rtol=1e-9)
        np.testing.assert_array_equal(iterative.stiffness_tensor_Pa,C)
    @unittest.skipUnless(importlib.util.find_spec("pyamg"),"optional real AMG provider")
    def test_medium_anisotropic_affine_patch_amg(self):
        n=5
        xyz=np.indices((n+1,n+1,n+1)).reshape(3,-1).T
        points=xyz*.02;rows=np.arange(len(points)).reshape((n+1,n+1,n+1))
        origin=np.indices((n,n,n)).reshape(3,-1).T
        cells=[]
        for order in permutations(range(3)):
            v=np.zeros(3,int);local=[rows[tuple(origin.T)]]
            for k in order:
                v[k]=1;local.append(rows[tuple((origin+v).T)])
            cells.append(np.column_stack(local))
        cells=np.concatenate(cells)
        ids=np.arange(len(points),dtype=np.uint64)+2**54+13
        cids=np.arange(len(cells),dtype=np.uint64)+2**54+1000
        b=Tet4Bundle(points,cells,ids,cids,np.full(len(cells),7,dtype=np.uint64),MAT,"m")
        rng=np.random.default_rng(89);a=rng.normal(size=(6,6))
        C=(a.T@a+np.diag([2,1,3,4,5,6]))*500
        eps=np.array([.002,-.001,.001,.001,.0005,-.0007])
        u=points@tensor(eps,.5).T
        boundary=np.any((xyz==0)|(xyz==n),axis=1)
        held={int(k):dict(zip("xyz",v)) for k,v in zip(ids[boundary],u[boundary])}
        r=solve_static_tet4(b,forces_by_id={},fixed_dofs_by_id={},prescribed_displacements_m_by_id=held,
            material_override=Material(stiffness_tensor=C),solver="amg-cg",return_cell_fields=True)
        np.testing.assert_array_equal(r.node_ids,ids)
        np.testing.assert_array_equal(r.stiffness_tensor_Pa,C)
        np.testing.assert_allclose(r.displacement_m,u,rtol=1e-9,atol=1e-11)
        np.testing.assert_allclose(r.cell_fields.stress_Pa,np.broadcast_to(tensor(C@eps,1),(len(cells),3,3)),rtol=1e-8,atol=1e-9)
        self.assertAlmostEqual(r.strain_energy_J/(.5*eps@C@eps*.1**3),1.,places=9)

if __name__=="__main__":unittest.main()
