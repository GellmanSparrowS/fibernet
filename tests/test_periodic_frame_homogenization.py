"""Synthetic analytical and 3D frame-cell checks."""
import unittest
import numpy as np
from scipy.linalg import lstsq
from scipy.spatial.transform import Rotation
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.homogenization import PeriodicFrameThermoelastic, homogenize_periodic_frame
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

def dense_thermal_oracle(g, shifts, materials, alpha, root_dofs, *, fields=False):
    """Independent full-element matrix, thermal eigen-displacement and Schur projection."""
    ids=sorted(g.nodes); rows={key:i for i,key in enumerate(ids)}
    K=np.zeros((6*len(ids),6*len(ids)));F=np.zeros((6*len(ids),7));H=np.zeros((7,7))
    terms=[]
    for eid,edge in g.edges.items():
        d=np.asarray(g.nodes[edge.node_j].position)-np.asarray(g.nodes[edge.node_i].position)+np.asarray(shifts.get(eid,(0,0,0)))
        m=materials[eid]
        ke=BeamFrameFEM(m.youngs_modulus,m.poissons_ratio)._assemble_3d_physical_stiffness(
            np.array([[0],[1]]),np.array([[0,0,0],d]),[edge.radius],None,[0],12).toarray()
        q=np.zeros((12,7));q[6:9,:6]=np.einsum('aij,j->ia',VOIGT,d);q[6:9,6]=-alpha[eid]*d
        ix=np.r_[6*rows[edge.node_i]+np.arange(6),6*rows[edge.node_j]+np.arange(6)]
        K[np.ix_(ix,ix)]+=ke;F[ix]+=ke@q;H+=q.T@ke@q
        terms.append((ix,ke,q))
    free=np.arange(root_dofs,K.shape[0]);v=np.zeros((K.shape[0],7))
    v[free]=np.linalg.solve(K[np.ix_(free,free)],-F[free])
    out=H+F.T@v
    def energy(z):
        return sum(.5*(v[ix]@z+q@z)@ke@(v[ix]@z+q@z) for ix,ke,q in terms)
    return (out,energy,v.reshape(len(ids),6,7)) if fields else (out,energy)


class TestFrameThermoelastic(unittest.TestCase):
    def test_uniform_and_heterogeneous_periodic_expansion(self):
        g,sh,materials=coupled()
        keys=sorted(g.edges);alpha={k:float(x) for k,x in zip(keys,np.linspace(-1e-5,4e-5,len(keys)))}
        kw=dict(length_unit='m',material_override=materials)
        baseline=homogenize_periodic_frame(g,[1,1,1],sh,**kw)
        uniform=homogenize_periodic_frame(g,[1,1,1],sh,thermal_expansion_per_K_by_edge_id=dict.fromkeys(keys,2e-5),**kw)
        self.assertIsInstance(uniform,PeriodicFrameThermoelastic)
        np.testing.assert_array_equal(uniform.stress_free_expansion_per_K,[2e-5]*3+[0.]*3)
        self.assertEqual(uniform.stress_free_internal_energy_density_J_per_m3_per_K2,0.)
        result=homogenize_periodic_frame(g,[1,1,1],sh,thermal_expansion_per_K_by_edge_id=alpha,**kw)
        for name,value in vars(baseline).items():
            # Conditioning estimates can vary with the underlying norm estimator;
            # physical fields must remain unchanged.
            if name not in ('scaled_normal_condition_estimate','principal_mode_roundoff_indicator_Pa'):
                np.testing.assert_array_equal(getattr(result.mechanical,name),value)
        H,stored,fields=dense_thermal_oracle(g,sh,materials,alpha,3,fields=True)
        self.assertEqual(result.mechanical.fluctuation_node_ids,tuple(sorted(g.nodes)))
        np.testing.assert_allclose(result.mechanical.translation_fluctuation_m,fields[:,:3,:6],rtol=1e-7,atol=1e-10)
        np.testing.assert_allclose(result.mechanical.rotation_fluctuation_rad,fields[:,3:,:6],rtol=1e-7,atol=1e-10)
        np.testing.assert_allclose(result.constrained_translation_fluctuation_m_per_K,fields[:,:3,6],rtol=1e-7,atol=1e-12)
        np.testing.assert_allclose(result.constrained_rotation_fluctuation_rad_per_K,fields[:,3:,6],rtol=1e-7,atol=1e-12)
        uniform_free=uniform.constrained_translation_fluctuation_m_per_K+uniform.mechanical.translation_fluctuation_m@uniform.stress_free_expansion_per_K
        np.testing.assert_allclose(uniform_free,0.,atol=1e-13)
        np.testing.assert_array_equal(uniform.stress_free_translation_fluctuation_m_per_K,np.zeros_like(uniform_free))
        np.testing.assert_array_equal(uniform.stress_free_rotation_fluctuation_rad_per_K,np.zeros_like(uniform_free))
        combined=result.mechanical.translation_fluctuation_m@result.stress_free_expansion_per_K+result.constrained_translation_fluctuation_m_per_K
        np.testing.assert_allclose(result.stress_free_translation_fluctuation_m_per_K,combined,rtol=1e-7,atol=1e-12)
        ref_free=fields@np.r_[result.stress_free_expansion_per_K,1.]
        np.testing.assert_allclose(result.stress_free_translation_fluctuation_m_per_K,ref_free[:,:3],rtol=1e-7,atol=1e-12)
        np.testing.assert_allclose(result.stress_free_rotation_fluctuation_rad_per_K,ref_free[:,3:],rtol=1e-7,atol=1e-12)
        raw=g.to_dict()
        for n in raw["nodes"]:n["position"]=(1000*np.asarray(n["position"])).tolist()
        for e in raw["edges"]:e["radius"]*=1000
        mm=homogenize_periodic_frame(StructureGraph.from_dict(raw),[1000]*3,sh,length_unit="mm",
            material_override=materials,thermal_expansion_per_K_by_edge_id=alpha)
        for field in ("constrained_translation_fluctuation_m_per_K","constrained_rotation_fluctuation_rad_per_K",
                      "stress_free_translation_fluctuation_m_per_K","stress_free_rotation_fluctuation_rad_per_K"):
            np.testing.assert_allclose(getattr(mm,field),getattr(result,field),rtol=1e-7,atol=1e-12)
        for v in (result.constrained_translation_fluctuation_m_per_K,result.constrained_rotation_fluctuation_rad_per_K):
            with self.assertRaises(ValueError):v.setflags(write=True)
        a=np.linalg.solve(H[:6,:6],-H[:6,6])
        np.testing.assert_allclose(result.constrained_stress_Pa_per_K,H[:6,6],rtol=1e-9,atol=1e-12)
        np.testing.assert_allclose(result.stress_free_expansion_per_K,a,rtol=1e-8,atol=1e-12)
        np.testing.assert_allclose(result.constrained_energy_density_J_per_m3_per_K2,stored(np.r_[np.zeros(6),1.]),rtol=1e-10)
        np.testing.assert_allclose(result.stress_free_internal_energy_density_J_per_m3_per_K2,stored(np.r_[a,1.]),rtol=1e-9)
        self.assertGreater(result.stress_free_internal_energy_density_J_per_m3_per_K2,0.)
        for field in (result.stress_free_expansion_per_K,result.constrained_stress_Pa_per_K):
            with self.assertRaises(ValueError):field.setflags(write=True)
        delta={k:2e-5+1e-7*value for k,value in alpha.items()}
        centered={k:v-2e-5 for k,v in delta.items()}
        p=homogenize_periodic_frame(g,[1,1,1],sh,thermal_expansion_per_K_by_edge_id=delta,**kw)
        q=homogenize_periodic_frame(g,[1,1,1],sh,thermal_expansion_per_K_by_edge_id=centered,**kw)
        self.assertGreater(p.stress_free_internal_energy_density_J_per_m3_per_K2,0.)
        np.testing.assert_allclose(p.stress_free_internal_energy_density_J_per_m3_per_K2,q.stress_free_internal_energy_density_J_per_m3_per_K2,rtol=1e-10)
        np.testing.assert_allclose(p.stress_free_translation_fluctuation_m_per_K,q.stress_free_translation_fluctuation_m_per_K,rtol=1e-10,atol=0.)
        np.testing.assert_allclose(p.stress_free_rotation_fluctuation_rad_per_K,q.stress_free_rotation_fluctuation_rad_per_K,rtol=1e-10,atol=0.)

    def test_rank_one_thermal_series(self):
        g,sh=rings(4,(0,));m=Material(youngs_modulus=E,poissons_ratio=NU)
        alpha={k:float(x)*1e-5 for k,x in zip(sorted(g.edges),[1,2,3,4])}
        r=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=m,thermal_expansion_per_K_by_edge_id=alpha)
        self.assertEqual(r.mechanical.kinematic_stiffness_rank,1)
        self.assertIsNone(r.stress_free_expansion_per_K)
        self.assertIsNone(r.stress_free_internal_energy_density_J_per_m3_per_K2)
        self.assertIsNone(r.stress_free_translation_fluctuation_m_per_K)
        self.assertIsNone(r.stress_free_rotation_fluctuation_rad_per_K)
        u=dict(zip(r.mechanical.fluctuation_node_ids,r.constrained_translation_fluctuation_m_per_K[:,0]))
        for eid,edge in g.edges.items():
            np.testing.assert_allclose((u[edge.node_j]-u[edge.node_i])/.25,alpha[eid]-2.5e-5,atol=1e-12)
        c=E*np.pi*RADIUS**2
        np.testing.assert_allclose(r.constrained_stress_Pa_per_K,[-c*2.5e-5,0,0,0,0,0],atol=1e-9)
        np.testing.assert_allclose(r.constrained_energy_density_J_per_m3_per_K2,.5*c*(2.5e-5)**2,rtol=1e-10)
        for invalid in ({next(iter(alpha)):1e-5},dict.fromkeys(alpha,float('nan')),dict.fromkeys(alpha,True)):
            with self.assertRaises((ValueError,TypeError)):
                homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=m,thermal_expansion_per_K_by_edge_id=invalid)

    def test_contractible_mismatch_and_mixed_domain(self):
        points=np.array([[0.,0,0],[.27,0.,0.],[.13,.21,0.]])
        edges=[(0,1),(1,2),(2,0)]
        vals=[1e-5,3e-5,8e-5];g=graph(points,edges)
        m=Material(youngs_modulus=4e6,poissons_ratio=.25)
        ma=dict.fromkeys(g.edges,m);alpha=dict(zip(sorted(g.edges),vals))
        r=homogenize_periodic_frame(g,[1,1,1],{},length_unit='m',material_override=ma,thermal_expansion_per_K_by_edge_id=alpha)
        _,stored=dense_thermal_oracle(g,{},ma,alpha,6)
        expected=stored(np.r_[np.zeros(6),1.])
        self.assertGreater(expected,0.)
        np.testing.assert_allclose(r.nonwinding_internal_energy_density_J_per_m3_per_K2,expected,rtol=1e-10)
        np.testing.assert_array_equal(r.constrained_stress_Pa_per_K,np.zeros(6))
        self.assertEqual(r.mechanical.kinematic_stiffness_rank,0)
        self.assertEqual(r.constrained_translation_fluctuation_m_per_K.shape,(0,3))
        self.assertEqual(r.constrained_rotation_fluctuation_rad_per_K.shape,(0,3))
        self.assertIsNone(r.stress_free_expansion_per_K)
        # Reuse the same physical triangle across a periodic seam.
        lift=np.array([[0,0,0],[1,0,0],[0,0,0]])
        g2=graph(points-lift,edges);sh={eid:tuple(lift[j]-lift[i]) for eid,(i,j) in zip(sorted(g2.edges),edges)}
        rr=homogenize_periodic_frame(g2,[1,1,1],sh,length_unit='m',material_override=ma,thermal_expansion_per_K_by_edge_id=alpha)
        np.testing.assert_allclose(rr.nonwinding_internal_energy_density_J_per_m3_per_K2,expected,rtol=1e-10)
        g3=graph(points,edges[:-1]);a3={k:v for k,v in zip(sorted(g3.edges),vals)}
        tree=homogenize_periodic_frame(g3,[1,1,1],{},length_unit='m',material_override=m,thermal_expansion_per_K_by_edge_id=a3)
        self.assertEqual(tree.nonwinding_internal_energy_density_J_per_m3_per_K2,0.)
        # Add the closed fragment to a full-rank winding frame. No stress
        # contribution from the fragment, but its energy is additive.
        winding,im,wm=coupled();wids=sorted(winding.nodes);idx={k:i for i,k in enumerate(wids)}
        wp=[np.asarray(winding.nodes[k].position) for k in wids]
        we=[(idx[e.node_i],idx[e.node_j]) for _,e in sorted(winding.edges.items())]
        ids=sorted(winding.edges);wa=dict.fromkeys(ids,2e-5)
        base=homogenize_periodic_frame(winding,[1,1,1],im,length_unit='m',material_override=wm,thermal_expansion_per_K_by_edge_id=wa)
        n=len(wp);mixed=graph(wp+list(points+[.1,.25,.36]),we+[(n+i,n+j) for i,j in edges])
        mm=dict(wm);am=dict(wa)
        for eid,val in zip(sorted(mixed.edges)[len(we):],vals):mm[eid]=m;am[eid]=val
        R=homogenize_periodic_frame(mixed,[1,1,1],im,length_unit='m',material_override=mm,thermal_expansion_per_K_by_edge_id=am)
        np.testing.assert_array_equal(R.mechanical.stiffness,base.mechanical.stiffness)
        np.testing.assert_array_equal(R.constrained_stress_Pa_per_K,base.constrained_stress_Pa_per_K)
        np.testing.assert_array_equal(R.stress_free_expansion_per_K,base.stress_free_expansion_per_K)
        np.testing.assert_allclose(R.stress_free_internal_energy_density_J_per_m3_per_K2,expected,rtol=1e-10)
        np.testing.assert_allclose(R.constrained_energy_density_J_per_m3_per_K2,base.constrained_energy_density_J_per_m3_per_K2+expected,rtol=1e-10)

if __name__=='__main__':unittest.main()
