"""Synthetic analytical and 3D frame-cell checks."""
import unittest
import numpy as np
from scipy.linalg import lstsq
from scipy.spatial.transform import Rotation
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.homogenization import homogenize_periodic_frame
from fibernet.sim.fem import BeamFrameFEM

E=1e9;NU=.3;RADIUS=.01
BASE=2**54
VOIGT=np.array([[[1,0,0],[0,0,0],[0,0,0]],[[0,0,0],[0,1,0],[0,0,0]],[[0,0,0],[0,0,0],[0,0,1]],[[0,0,0],[0,0,.5],[0,.5,0]],[[0,0,.5],[0,0,0],[.5,0,0]],[[0,.5,0],[.5,0,0],[0,0,0]]])
def graph(points,edges,radius=RADIUS):
    return StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=BASE+i,position=np.asarray(v).tolist()) for i,v in enumerate(points)],
        edges=[dict(id=BASE+1000+k,node_i=BASE+i,node_j=BASE+j,radius=radius) for k,(i,j) in enumerate(edges)]))
def rings(n,directions=(0,1,2)):
    points=[np.zeros(3)];edges=[];shift={}
    for axis in directions:
        v=np.eye(3)[axis];ids=[0]
        for i in range(1,n):ids.append(len(points));points.append(i/n*v)
        for k,(i,j) in enumerate(zip(ids,ids[1:]+[0])):
            eid=BASE+1000+len(edges);edges.append((i,j));shift[eid]=v.astype(int) if k==n-1 else (0,0,0)
    return graph(points,edges),shift
def coupled():
    directions=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)])
    points=[np.zeros(3)];edges=[];sh={};materials={}
    for j,v in enumerate(directions):
        idx=[]
        for u in (.23,.61):idx.append(len(points));points.append(v*u)
        for k,(a,b) in enumerate(zip([0,*idx],[*idx,0])):
            eid=BASE+1000+len(edges);edges.append((a,b));sh[eid]=tuple(v) if k==2 else (0,0,0)
            materials[eid]=Material(youngs_modulus=4e6*(1.1+.17*j)*[1.,2.,.6][k],poissons_ratio=.25)
    for a,b in ((1,3),(2,4),(3,5),(4,6),(7,9),(8,10),(9,11),(10,12),(1,11),(2,12),(5,7),(6,8)):
        eid=BASE+1000+len(edges);edges.append((a,b));sh[eid]=(0,0,0);materials[eid]=Material(youngs_modulus=4e6*(.9+len(edges)*.015),poissons_ratio=.25)
    return graph(points,edges),sh,materials
def dense_oracle(g,sh,ma):
    # Independent full 12-DOF stiffness assembly, no reduced local Cholesky.
    ids=sorted(g.nodes);rows={i:k for k,i in enumerate(ids)};n=6*len(ids)
    K=np.zeros((n,n));F=np.zeros((n,6));A=np.zeros((6,6))
    for k,e in g.edges.items():
        d=np.asarray(g.nodes[e.node_j].position)-np.asarray(g.nodes[e.node_i].position)+sh[k]
        sec=ma[k]
        T=BeamFrameFEM(sec.youngs_modulus,sec.poissons_ratio)._assemble_3d_physical_stiffness(np.array([[0],[1]]),np.array([[0,0,0],d]),[e.radius],None,[0],12).toarray()
        macro=np.zeros((12,6));macro[6:9]=np.einsum('aij,j->ia',VOIGT,d)
        ix=np.r_[6*rows[e.node_i]+np.arange(6),6*rows[e.node_j]+np.arange(6)]
        K[np.ix_(ix,ix)]+=T;F[ix]+=T@macro;A+=macro.T@T@macro
    X,_,_,_=lstsq(K[3:,3:],-F[3:],cond=1e-12)
    return A+F[3:].T@X
class TestFrameHomogenization(unittest.TestCase):
    def test_analytical_shear_and_axial(self):
        area=np.pi*RADIUS**2;I=np.pi*RADIUS**4/4;G=E/(2*(1+NU))
        for n in (3,6):
            g,sh=rings(n)
            for model,phi in [('euler_bernoulli',0.),('timoshenko',12*E*I/(.9*G*area))]:
                with self.subTest(n=n,model=model):
                    r=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=Material(youngs_modulus=E,poissons_ratio=NU),beam_model=model)
                    np.testing.assert_allclose(r.stiffness,np.diag([E*area]*3+[6*E*I/(1+phi)]*3),rtol=2e-9,atol=1e-7)
                    self.assertEqual(r.beam_model,model);self.assertEqual(r.stiffness_unit,'Pa');self.assertEqual(r.principal_modes_above_indicator,6);self.assertEqual(r.kinematic_stiffness_rank,6)
                    self.assertLess(r.energy_stress_relative,1e-7)
    def test_exact_winding_stiffness_rank(self):
        for directions,expected in [((0,),1),((0,1),3),((0,1,2),6)]:
            g,sh=rings(3,directions)
            r=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m')
            self.assertEqual(r.kinematic_stiffness_rank,expected)
        # Disjoint winding components impose different restrictions:
        # six independent outer products span the space of symmetric strains.
        dirs=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)])
        for count in (2,3,6):
            points=[];edges=[];sh={}
            for k,v in enumerate(dirs[:count]):
                root=len(points);base=np.array([.015*k,.13*k,.22*k])
                points.extend([base,base+.3*v,base+.6*v])
                for a,b,image in [(root,root+1,(0,0,0)),(root+1,root+2,(0,0,0)),(root+2,root,tuple(v))]:
                    sh[BASE+1000+len(edges)]=image;edges.append((a,b))
            r=homogenize_periodic_frame(graph(points,edges),[1,1,1],sh,length_unit='m')
            self.assertEqual(r.kinematic_stiffness_rank,count)
            self.assertEqual(r.principal_modes_above_indicator,count)

    def test_single_winding(self):
        g,sh=rings(4,(0,))
        ma={k:Material(youngs_modulus=E*(1+i%2),poissons_ratio=NU) for i,k in enumerate(g.edges)}
        r=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=ma)
        ref=np.zeros((6,6));ref[0,0]=4/3*E*np.pi*RADIUS**2
        np.testing.assert_allclose(r.stiffness,ref,rtol=1e-9,atol=1e-7)
        self.assertEqual(r.principal_modes_above_indicator,1);self.assertEqual(r.kinematic_stiffness_rank,1)
    def test_heterogeneous_full_frame_and_rotated_gauge(self):
        g,sh,ma=coupled()
        r=homogenize_periodic_frame(g,np.eye(3),sh,length_unit='m',material_override=ma)
        reference=dense_oracle(g,sh,ma)
        np.testing.assert_allclose(r.stiffness,reference,rtol=1e-7,atol=1e-7)
        uniform=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=Material(youngs_modulus=4e6,poissons_ratio=.25))
        self.assertGreater(np.linalg.norm(r.stiffness-uniform.stiffness)/np.linalg.norm(uniform.stiffness),.1)
        Q=Rotation.from_rotvec([.45,.8,-.3]).as_matrix()
        raw=g.to_dict();rng=np.random.default_rng(2312);lift={k:rng.integers(-2,3,3) for k in g.nodes}
        for d in raw['nodes']:d['position']=(1000*(Q@(np.array(d['position'])+lift[d['id']])+np.array([.1,-.2,.3]))).tolist()
        for d in raw['edges']:d['radius']*=1000
        images={k:tuple(int(x) for x in np.asarray(sh[k])+lift[e.node_i]-lift[e.node_j]) for k,e in g.edges.items()}
        rot=homogenize_periodic_frame(StructureGraph.from_dict(raw),1000*Q,images,length_unit='mm',material_override=ma)
        tb=np.einsum('ki,akl,lj->aij',Q,VOIGT,Q);T=np.array([tb[:,0,0],tb[:,1,1],tb[:,2,2],2*tb[:,1,2],2*tb[:,0,2],2*tb[:,0,1]])
        np.testing.assert_allclose(rot.stiffness,T.T@r.stiffness@T,rtol=1e-7,atol=1e-7)
        with self.assertRaises(ValueError):r.stiffness.setflags(write=True)
    def test_sparse_replicated_welded_cell(self):
        g,sh,ma=coupled();r=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=ma)
        ids=sorted(g.nodes);row={k:n for n,k in enumerate(ids)};n=len(ids);N=2
        pts=[];edges=[];images={};materials={}
        for c in np.ndindex(N,N,N):
            cell=np.array(c);off=np.ravel_multi_index(c,(N,)*3)*n
            pts.extend([(g.nodes[k].position+cell).tolist() for k in ids])
            for k,e in g.edges.items():
                dest=cell+np.array(sh[k]);wrapped=dest%N
                joff=np.ravel_multi_index(tuple(wrapped),(N,)*3)*n
                eid=BASE+1000+len(edges);edges.append((off+row[e.node_i],joff+row[e.node_j]))
                images[eid]=tuple((dest-wrapped)//N);materials[eid]=ma[k]
        # Independent component contributes only to affine, not relaxed stiffness.
        k=len(pts);pts.extend([[.11,.2,.3],[.31,.2,.3]])
        edges.append((k,k+1))
        out=homogenize_periodic_frame(graph(pts,edges),[2,2,2],images,length_unit='m',material_override=materials)
        np.testing.assert_allclose(out.stiffness,r.stiffness,rtol=1e-8,atol=1e-8)
        self.assertEqual(out.ignored_nonwinding_components,1)
        self.assertEqual(len(edges),241)
        self.assertLess(out.equilibrium_force_relative,1e-8)
        self.assertLess(out.equilibrium_moment_relative,1e-8)
        self.assertLess(out.energy_stress_relative,1e-8)

    def test_nonwinding_and_input_errors(self):
        g=graph([(0,0,0),(.2,0,0)],[(0,1)])
        r=homogenize_periodic_frame(g,[1,1,1],{},length_unit='m')
        self.assertTrue(np.all(r.stiffness==0));self.assertEqual(r.kinematic_stiffness_rank,0);self.assertGreater(np.linalg.norm(r.affine_stiffness),0)
        for cell,sh,extra in [([1,1,0],{},{}),(np.diag([-1,1,1]),{},{}),([1,1,1],{BASE+1000:(1.,0,0)},{}),([1,1,1],{True:(1,0,0)},{}),([1,1,1],{},dict(beam_model='unknown')),([1,1,1],{},dict(material_override={BASE+1001:Material()}))]:
            with self.subTest(cell=cell,sh=sh,extra=extra),self.assertRaises((TypeError,ValueError)):
                homogenize_periodic_frame(g,cell,sh,length_unit='m',**extra)
if __name__=='__main__':unittest.main()
