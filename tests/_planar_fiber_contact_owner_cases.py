import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.spatial.transform import Rotation
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.planar_fiber_contact import PlanarFiberContact
from fibernet.sim.cohesive_interface import cohesive_density

R=.5e-6;reach=.25e-6;k=1e6;w=3e-11

def graph(x,e=None,unit=1.):
    if e is None:e=np.arange(len(x)).reshape(-1,2)
    return StructureGraph.from_numpy(np.asarray(x)/unit,np.asarray(e),R/unit,dimension=3,node_ids=np.arange(len(x),dtype=np.int64)+2**54,edge_ids=np.arange(len(e),dtype=np.int64)+2**55)

def owner(g,**kwargs):return PlanarFiberContact(g,length_unit=kwargs.pop('length_unit','m'),repulsion_stiffness_J_per_m3=kwargs.pop('k',k),work_per_length_J_per_m=kwargs.pop('w',w),interaction_range_m=kwargs.pop('reach',reach),**kwargs)

def oracle(p,r=R,ell=reach,work=w,stiff=k):
    L=np.linalg.norm(p[1]-p[0]);g=p[:,2]-r
    def func(t):
        h=(1-t)*g[0]+t*g[1];co,dc=cohesive_density(float(h),work,ell);rp=.5*stiff*min(h,0)**2;d=dc+stiff*min(h,0)
        return np.array([rp,co,-d*(1-t),-d*t])
    cuts=[(v-g[0])/(g[1]-g[0]) for v in (0,ell) if g[0]!=g[1] and 0<(v-g[0])/(g[1]-g[0])<1]
    return L*quad_vec(func,0,1,points=cuts,epsabs=1e-22,epsrel=1e-11)[0]

@pytest.mark.parametrize('gaps',[(-1e-8,-1e-8),(-1e-8,3e-7),(0.,2e-7),(1e-7,1e-7),(3e-7,4e-7),(1e-7,-1e-8)])
def test_exact_piecewise_quintic_oracle(gaps):
    p=np.array([[0.,0.,R+gaps[0]],[5e-6,0.,R+gaps[1]]]);z=owner(graph(p)).evaluate();ref=oracle(p)
    np.testing.assert_allclose([z.repulsive_energy_J,z.cohesive_energy_J],ref[:2],atol=1e-24,rtol=1e-10);np.testing.assert_allclose(z.forces_N[:,2],ref[2:],atol=1e-18,rtol=1e-10);np.testing.assert_array_equal(z.forces_N[:,:2],0.);np.testing.assert_array_equal(z.plane_reaction_N,-z.forces_N.sum(0))

def test_shared_nodes_heterogeneous_materials_and_virtual_work():
    p=np.array([[0,0,R-1e-8],[5e-6,0,R+1e-7],[1e-5,0,R+3e-7]]);e=np.array([[0,1],[1,2]]);g=graph(p,e);ids=sorted(g.edges);m={ids[0]:w,ids[1]:2*w};o=owner(g,w=m);z=o.evaluate();q1=oracle(p[:2]);q2=oracle(p[1:],work=2*w);expect=np.array([q1[2],q1[3]+q2[2],q2[3]]);np.testing.assert_allclose(z.forces_N[:,2],expect,rtol=1e-10,atol=1e-20)
    d=np.array([[0.,0.,.2],[0.,0.,-.1],[0.,0.,.3]]);h=1e-11;fd=(o.evaluate(p+h*d).energy_J-o.evaluate(p-h*d).energy_J)/(2*h);np.testing.assert_allclose(fd,-np.sum(z.forces_N*d),rtol=1e-7,atol=1e-19)
    assert min(o.node_ids)>2**53 and min(o.edge_ids)>2**53 and not z.forces_N.flags.writeable;assert z.energy_J==z.repulsive_energy_J+z.cohesive_energy_J

def test_rotation_translation_units_and_stable_pose_mapping():
    p=np.array([[0,0,R-1e-8],[5e-6,1e-6,R+1e-7]]);g=graph(p);b=owner(g).evaluate();Q=Rotation.from_euler('xyz',[21,34,12],degrees=True).as_matrix();n=Q[:,2];shift=np.array([.0001,-.0002,.0003]);x=p@Q.T+shift
    o=owner(graph(x,unit=1e-6),length_unit='um',normal=n,offset_m=float(shift@n));r=o.evaluate(dict(zip(o.node_ids,x)));np.testing.assert_allclose(r.forces_N,b.forces_N@Q.T,rtol=1e-10,atol=1e-19);np.testing.assert_allclose(r.energy_J,b.energy_J,rtol=1e-10);np.testing.assert_allclose(r.contact_reference_length_m,b.contact_reference_length_m,rtol=1e-9)

def test_invalid_pose_parameter_and_zero_adhesion():
    p=np.array([[0,0,R+1e-7],[5e-6,0,R+1e-7]]);g=graph(p);o=owner(g,w=0.);z=o.evaluate();assert z.energy_J==0 and z.adhesive_reference_length_m==0
    for v in (True,-1.,1e-200,{}):
        with pytest.raises(ValueError):owner(g,w=v)
    with pytest.raises(ValueError):owner(g,normal=[0,0,2])
    with pytest.raises(ValueError):o.evaluate(np.ma.array(p,mask=[[0,1,0],[0,0,0]]))
    with pytest.raises(ValueError):o.evaluate({o.node_ids[0]:p[0]})
    deep=p.copy();deep[:,2]=0.;
    with pytest.raises(ValueError,match='penetration'):o.evaluate(deep)
    stretch=p.copy();stretch[1,0]*=2
    with pytest.raises(ValueError,match='length'):o.evaluate(stretch)

def test_no_temporal_masked_or_nonstr_units():
    p=np.array([[0,0,R+1e-7],[5e-6,0,R+1e-7]]);g=graph(p)
    for v in (np.timedelta64(1),np.timedelta64(1,'s'),np.datetime64('2026-01-01'),np.ma.masked):
        with pytest.raises(ValueError):owner(g,w=v)
        with pytest.raises(ValueError):owner(g,offset_m=v)
    with pytest.raises(ValueError):owner(g,length_unit=np.array(['m']))

def test_local_tangent_is_force_derivative():
    from fibernet.sim.planar_fiber_contact import _plane_terms
    a=np.array([-1e-8,1e-7,3e-7,-1e-8]);b=np.array([3e-7,1e-7,4e-7,-2e-8]);Rr=np.full(4,reach);W=np.full(4,w);K=np.full(4,k);h=1e-12
    *_,H=_plane_terms(a,b,Rr,W,K,tangent=True)
    for i in range(2):
        ap=a+h if i==0 else a;am=a-h if i==0 else a;bp=b+h if i==1 else b;bm=b-h if i==1 else b
        fp=_plane_terms(ap,bp,Rr,W,K)[2];fm=_plane_terms(am,bm,Rr,W,K)[2]
        np.testing.assert_allclose(-(fp-fm)/(2*h),H[:,:,i],rtol=1e-7,atol=1e-6)

def test_explicit_mask_even_when_clear_and_bad_vector_shapes():
    p=np.array([[0,0,R+1e-7],[5e-6,0,R+1e-7]]);g=graph(p);o=owner(g)
    for bad in (np.ma.array(p,mask=False),np.ma.array(p,mask=np.zeros_like(p,dtype=bool))):
        with pytest.raises(ValueError):o.evaluate(bad)
    for bad in (np.ma.array([0.,0.,1.],mask=False),0.,None,'xyz'):
        with pytest.raises(ValueError):owner(g,normal=bad)
    with pytest.raises(ValueError):owner(g,w=np.ma.array(w,mask=False))
    with pytest.raises(ValueError):o.evaluate(dict(zip(o.node_ids,[np.ma.array(p[0],mask=False),p[1]])))

def test_reference_snapshot_detached_from_mutated_graph_and_inputs():
    p=np.array([[0.,0.,R+1e-7],[5e-6,0.,R+1e-7]]);g=graph(p);work={next(iter(g.edges)):w};o=owner(g,w=work);r=o.evaluate()
    g.set_node_position(o.node_ids[0],[0.,0.,R+2e-7]);work[next(iter(work))]=0.
    rr=o.evaluate();np.testing.assert_array_equal(rr.forces_N,r.forces_N);assert rr.energy_J==r.energy_J
    actual=o.evaluate({k:g.nodes[k].position for k in o.node_ids});assert actual.energy_J!=r.energy_J


def test_plane_rejects_ambiguous_vectors_underflow_and_mutated_identities():
    from fractions import Fraction
    g=StructureGraph.from_numpy([[0.,0.,.6e-6],[5e-6,0.,.6e-6]],[[0,1]],.5e-6,dimension=3)
    def owner(**extra):
        return PlanarFiberContact(g,length_unit='m',repulsion_stiffness_J_per_m3=1e6,**extra)
    for n in ({0.,.6,.8},{0.:10,.6:20,.8:30}):
        with pytest.raises(ValueError):owner(normal=n)
    for w in (np.longdouble('1e-400'),Fraction(1,10**400)):
        if w!=0:
            with pytest.raises(ValueError):owner(work_per_length_J_per_m=w)
    g.nodes[0].node_id=10
    with pytest.raises(ValueError,match='node identity'):owner()
    g.nodes[0].node_id=0;g.edges[0].edge_id=10
    with pytest.raises(ValueError,match='edge identity'):owner()
