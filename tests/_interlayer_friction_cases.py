import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from fibernet import StructureGraph
from fibernet.sim.interlayer_fiber_contact import prepare_interlayer_friction

def grid(large=True):
    p=np.array([[-5e-6,0.,0.],[5e-6,0.,0.],[-5e-6,10e-6,0.],[5e-6,10e-6,0.],
                 [0.,-5e-6,2e-6],[0.,5e-6,2e-6],[10e-6,-5e-6,2e-6],[10e-6,5e-6,2e-6]])
    ei=[2**140+v for v in [30,7,19,5]];ni=[2**130+v for v in [31,4,17,25,9,1,38,27]]
    g=StructureGraph.from_numpy(p,[[0,1],[2,3],[4,5],[6,7]],np.full(4,.85e-6),dimension=3,node_ids=ni,edge_ids=ei,tolerance=1e-12)
    return g,ni,ei,p

def prepare(g,ei,mu=.35,scale=1.,**extra):
    kw=dict(group_a_edge_ids=ei[:2],group_b_edge_ids=ei[2:],length_unit='m',sample_spacing_m=2e-7,motion_limit_m=1.5e-6,normal_density_N_per_m3=8e11*scale,tangent_density_N_per_m3=8e11*scale,friction_coefficient=mu)
    kw.update(extra)
    return prepare_interlayer_friction(g,**kw)

def shear(owner,ni):
    ids=owner.node_ids;up=np.asarray([k in ni[4:] for k in ids]);P=np.zeros((len(ids),3));S=np.zeros_like(P)
    state=owner.initial_state();P[up,2]=-.45e-6
    t=owner.trial(state,node_ids=ids,displacement_m=P,spin_increment_rad=S)
    assert t.active_samples>0 and t.normal_energy_J>0.
    P[up,0]=.25e-6
    a=owner.trial(t.state,node_ids=ids,displacement_m=P,spin_increment_rad=S)
    b=owner.trial(t.state,node_ids=ids,displacement_m=P,spin_increment_rad=S)
    np.testing.assert_array_equal(a.forces_N,b.forces_N)
    assert a.force_balance_relative<1e-12 and a.moment_balance_relative<1e-12
    assert a.state.displacement_m.flags.writeable is False and a.forces_N.flags.writeable is False
    return a,up

def test_exact_huge_ids_coefficients_and_release():
    g,ni,ei,p=grid()
    a=prepare(g,ei);b=prepare(g,ei,scale=2);z=prepare(g,ei,mu=0.)
    assert a.node_ids==tuple(sorted(ni))
    x,up=shear(a,ni);y,_=shear(b,ni);q,_=shear(z,ni)
    assert x.dissipation_J>0 and q.dissipation_J==0 and q.spring_energy_J==0
    np.testing.assert_allclose(y.forces_N,2*x.forces_N,rtol=1e-13,atol=1e-22)
    np.testing.assert_allclose(y.dissipation_J,2*x.dissipation_J,rtol=1e-13)
    P=x.state.displacement_m.copy();P[up,2]=.15e-6
    released=a.trial(x.state,node_ids=a.node_ids,displacement_m=P,spin_increment_rad=np.zeros_like(P))
    assert released.active_samples==0 and released.spring_energy_J==0.
    np.testing.assert_array_equal(released.forces_N,0.)

def test_rigid_rotation_of_accepted_loaded_pose_is_objective():
    g,ni,ei,p=grid();owner=prepare(g,ei)
    a,up=shear(owner,ni)
    ref=p[[ni.index(k) for k in owner.node_ids]];pose=ref+a.state.displacement_m
    # modest physical common motion inside declared broad-phase envelope
    w=np.array([.025,-.03,.015]);Q=Rotation.from_rotvec(w).as_matrix();u=pose@Q.T-ref
    b=owner.trial(a.state,node_ids=owner.node_ids,displacement_m=u,spin_increment_rad=np.tile(w,(len(ref),1)))
    assert b.dissipation_J<1e-22
    np.testing.assert_allclose(b.forces_N,a.forces_N@Q.T,rtol=1e-10,atol=1e-19)
    np.testing.assert_allclose(b.moments_Nm,a.moments_Nm@Q.T,rtol=1e-10,atol=1e-25)
    assert abs(b.spring_energy_J-a.spring_energy_J)<1e-10*max(a.spring_energy_J,1e-30)

def test_reject_ambiguous_or_outside_domain():
    g,ni,ei,_=grid();a=prepare(g,ei);b=prepare(g,ei)
    state=a.initial_state();P=np.zeros((len(a.node_ids),3))
    for ids in (a.node_ids[::-1],np.array(a.node_ids,dtype=float),np.ma.array(a.node_ids,dtype=object,mask=[True]+[False]*7)):
        with pytest.raises(ValueError):a.trial(state,node_ids=ids,displacement_m=P,spin_increment_rad=P)
    with pytest.raises(ValueError):a.trial(b.initial_state(),node_ids=a.node_ids,displacement_m=P,spin_increment_rad=P)
    with pytest.raises(ValueError):a.trial(state,node_ids=a.node_ids,displacement_m=P+2e-6,spin_increment_rad=P)
    with pytest.raises(ValueError):a.trial(state,node_ids=a.node_ids,displacement_m=P,spin_increment_rad=P+.21)
    with pytest.raises(ValueError):prepare(g,ei,sample_spacing_m=1e-6)
    with pytest.raises(ValueError):prepare(g,ei,group_b_edge_ids=ei[2:3])
    with pytest.raises(ValueError):prepare(g,ei,group_a_edge_ids=np.ma.array(ei[:2],dtype=object,mask=[True,False]))
    groups={eid:2**150+i%2 for i,eid in enumerate(ei)};lo=2**150;hi=lo+1
    law={(lo,lo):(8e11,8e11,.0),(lo,hi):(8e11,8e11,.35),(hi,lo):(8e11,8e11,.35),(hi,hi):(8e11,8e11,.7)}
    c=prepare(g,ei,contact_groups_by_edge_id=groups,interface_laws_by_group_pair=law)
    x,_=shear(c,ni);assert np.isfinite(x.dissipation_J)

@pytest.mark.parametrize('scale',[1000.,.1])
def test_dimensional_similarity_with_fixed_contact_density(scale):
    g,ni,ei,p=grid();a=prepare(g,ei)
    edges=[[0,1],[2,3],[4,5],[6,7]]
    bgraph=StructureGraph.from_numpy(p*scale,edges,np.full(4,.85e-6*scale),dimension=3,node_ids=ni,edge_ids=ei,tolerance=1e-12*scale)
    b=prepare(bgraph,ei,sample_spacing_m=2e-7*scale,motion_limit_m=1.5e-6*scale)
    ids=a.node_ids;up=np.asarray([k in ni[4:] for k in ids]);U=np.zeros((len(ids),3));S=np.zeros_like(U)
    sa=a.initial_state();sb=b.initial_state()
    for dx,dz in ((0.,-.45e-6),(.25e-6,-.45e-6),(.25e-6,.15e-6)):
        U[up,0]=dx;U[up,2]=dz
        x=a.trial(sa,node_ids=ids,displacement_m=U,spin_increment_rad=S)
        y=b.trial(sb,node_ids=ids,displacement_m=U*scale,spin_increment_rad=S)
        np.testing.assert_allclose(y.forces_N/scale**3,x.forces_N,rtol=1e-9,atol=2e-19)
        np.testing.assert_allclose(y.moments_Nm/scale**4,x.moments_Nm,rtol=1e-9,atol=2e-25)
        for k in ('normal_energy_J','spring_energy_J','dissipation_J'):
            np.testing.assert_allclose(getattr(y,k)/scale**4,getattr(x,k),rtol=1e-9,atol=1e-24)
        sa=x.state;sb=y.state

def test_state_array_metadata_and_edited_graph_validation():
    g,ni,ei,_=grid();p=prepare(g,ei);s=p.initial_state()
    view=s.displacement_m;view.shape=(3,8)
    assert s.displacement_m.shape==(8,3)
    q=np.zeros((8,3));p.trial(s,node_ids=p.node_ids,displacement_m=q,spin_increment_rad=q)
    g.nodes[ni[0]].node_id=ni[1]
    with pytest.raises(ValueError):prepare(g,ei)
    g.nodes[ni[0]].node_id=ni[0]
    g.nodes[ni[0]].position=np.ma.array([0.,0.,0.],mask=[False,False,True])
    with pytest.raises(ValueError):prepare(g,ei)

@pytest.mark.skipif(np.dtype(np.longdouble).itemsize<=8,reason='no distinct long double')
def test_longdouble_admission():
    g,ni,ei,_=grid()
    eps=np.nextafter(np.longdouble(.35),np.longdouble(1.))
    with pytest.raises(ValueError):prepare(g,ei,mu=eps)
    v=np.array(g.nodes[ni[0]].position,dtype=np.longdouble)
    v[0]=np.nextafter(v[0],np.longdouble(0.))
    g.nodes[ni[0]].position=v
    with pytest.raises(ValueError):prepare(g,ei)

@pytest.mark.parametrize('factor,unit',[(1.,'m'),(.01,'cm'),(.001,'mm'),(1e-6,'um')])
@pytest.mark.parametrize('count',[1,3,8])
def test_sample_count_unit_tie_and_contact_invariance(factor,unit,count):
    h=3e-6/count;r=3.1e-6
    p=np.array([[0,1.5e-6,0],[3e-6,1.5e-6,0],[1.5e-6,0,7e-6],[1.5e-6,3e-6,7e-6]])
    def q(f,u):
        g=StructureGraph.from_numpy(p/f,[[0,1],[2,3]],[r/f,r/f],dimension=3,tolerance=1e-12/f)
        owner=prepare_interlayer_friction(g,group_a_edge_ids=[0],group_b_edge_ids=[1],length_unit=u,sample_spacing_m=h,motion_limit_m=1e-6,normal_density_N_per_m3=1e12,tangent_density_N_per_m3=1e12,friction_coefficient=0.)
        d=np.zeros((4,3));d[2:,2]=-.85e-6
        z=owner.trial(owner.initial_state(),node_ids=owner.node_ids,displacement_m=d,spin_increment_rad=np.zeros_like(d))
        return owner.candidate_count,z
    a,x=q(1.,'m');b,y=q(factor,unit)
    assert a==b and x.active_samples==y.active_samples
    np.testing.assert_allclose(x.forces_N,y.forces_N,rtol=1e-11,atol=1e-19)
    np.testing.assert_allclose(x.normal_energy_J,y.normal_energy_J,rtol=1e-11,atol=1e-24)

def test_sample_spacing_roundoff_not_relaxed_geometry():
    from fibernet.sim._distributed_material_contact import _FixedSurface
    h=1.3e-6
    d=np.array([[0.,0.,0.],[h,0.,0.]])
    E=np.array([[0,1]],dtype=np.int64)
    a=_FixedSurface(d,E,np.array([np.nextafter(h,0.)]),h,1e-6)
    assert len(a.k)==1
    b=_FixedSurface(d*(1+1e-9),E,np.array([h]),h,1e-6)
    assert len(b.k)==2
    with pytest.raises(ValueError):_FixedSurface(d,E,np.array([h*(1-1e-9)]),h,1e-6)

def test_trial_state_snapshot_matches_evaluated_pose_even_for_array_subclass():
    class WrongBytes(np.ndarray):
        def tobytes(self,*a,**kw):
            return np.zeros(np.asarray(self).shape,dtype=np.float64).tobytes()
    g,ni,ei,_=grid();owner=prepare(g,ei);state=owner.initial_state()
    ids=owner.node_ids;up=np.asarray([k in ni[4:] for k in ids]);U=np.zeros((len(ids),3));S=np.zeros_like(U)
    U[up,2]=-.45e-6
    a=owner.trial(state,node_ids=ids,displacement_m=U,spin_increment_rad=S)
    U[up,0]=.25e-6
    b=owner.trial(a.state,node_ids=ids,displacement_m=U.view(WrongBytes),spin_increment_rad=S.view(WrongBytes))
    c=owner.trial(a.state,node_ids=ids,displacement_m=U,spin_increment_rad=S)
    np.testing.assert_array_equal(b.state.displacement_m,U)
    np.testing.assert_array_equal(b.forces_N,c.forces_N)
    assert b.spring_energy_J==c.spring_energy_J>0.
    U[up,2]=.15e-6
    r=owner.trial(b.state,node_ids=ids,displacement_m=U,spin_increment_rad=S)
    assert r.active_samples==0 and r.spring_energy_J==0.
