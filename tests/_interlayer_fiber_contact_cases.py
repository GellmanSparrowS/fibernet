"""Private verification for the prospective interlayer fiber-contact operator."""
import math
import numpy as np
import pytest
from scipy.integrate import quad
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.interlayer_fiber_contact import InterlayerFiberContact

_A=.020
_R=.003
_S=.001
_K=2e6
_W=.05

def rods(h,perpendicular):
    g=StructureGraph(dimension=3,tolerance=1e-10)
    p=[[-_A/2,0,0],[_A/2,0,0]]
    p+=([[0,-_A/2,h],[0,_A/2,h]] if perpendicular else [[-_A/2,0,h],[_A/2,0,h]])
    ids=[g.add_node(q) for q in p]
    a=g.add_edge(ids[0],ids[1],radius=.0014)
    b=g.add_edge(ids[2],ids[3],radius=.0016)
    return g,[a],[b]

def solver(g,a,b,**opts):
    return InterlayerFiberContact(g,group_a_edge_ids=a,group_b_edge_ids=b,
               repulsion_stiffness_J_per_m4=_K,work_per_pair_length_J_per_m2=opts.pop('w',_W),
               interaction_range_m=_S,**opts)

def independent_rod_energy(h,cross,work):
    """Use the separation measure, not the moment quadrature or its kernel."""
    cut=max(0,(_R+_S)**2-h*h)
    if cut==0:
        return 0.
    def d2_density(t):
        d2=h*h+t
        g=(d2-_R**2)/(2*_R)
        if g<0:
            return .5*_K*g*g-work
        z=min(1.,(d2-_R**2)/((_R+_S)**2-_R**2))
        return work*(-1+10*z**3-15*z**4+6*z**5)
    br=max(0.,_R**2-h*h)
    if cross:
        return math.pi*quad(d2_density,0,cut,epsabs=1e-18,points=[br])[0]
    return 2*quad(lambda u:(_A-u)*d2_density(u*u),0,math.sqrt(cut),epsabs=1e-18,points=[math.sqrt(br)])[0]

@pytest.mark.parametrize('perp',(True,False))
@pytest.mark.parametrize('h',(.0027,.0032,.00395,.00405))
def test_pair_has_independent_energy_and_zero_net_force_or_torque(h,perp):
    g,a,b=rods(h,perp)
    m=solver(g,a,b,quadrature_order=12)
    x=m.evaluate()
    e=independent_rod_energy(h,perp,_W)
    assert x.energy_J==pytest.approx(e,rel=2e-5,abs=1e-14)
    assert x.energy_J==pytest.approx(x.repulsive_energy_J+x.cohesive_energy_J,abs=1e-18)
    p=np.array([n.position for n in g.nodes.values()])
    np.testing.assert_allclose(np.sum(x.forces_N,axis=0),0,atol=1e-14)
    np.testing.assert_allclose(np.sum(np.cross(p,x.forces_N),axis=0),0,atol=1e-14)
    if h>_R+_S:
        assert x.energy_J==0 and not x.forces_N.any()
    elif h>_R:
        assert x.repulsive_energy_J==0 and x.cohesive_energy_J<0
        assert x.forces_N[2:,2].sum()<0.
        z=solver(g,a,b,w=0.).evaluate()
        assert z.energy_J==0 and not z.forces_N.any()
    else:
        assert x.repulsive_energy_J>0 and x.cohesive_energy_J<0

def test_finite_difference_is_nodal_force_with_frozen_positions():
    g,a,b=rods(.0033,True)
    p={i:n.position for i,n in g.nodes.items()}
    M=solver(g,a,b)
    q=M.evaluate(p)
    for row,i in enumerate(q.node_ids):
        for d in range(3):
            dx=2e-8*np.eye(3)[d]
            u=M.evaluate({**p,i:p[i]+dx}).energy_J
            v=M.evaluate({**p,i:p[i]-dx}).energy_J
            assert q.forces_N[row,d]==pytest.approx(-(u-v)/4e-8,abs=2e-11)
    with pytest.raises(ValueError,match='WRITEABLE'):
        q.forces_N.setflags(write=True)

def test_both_graph_work_budgets_fail_closed(monkeypatch):
    from fibernet.sim import interlayer_fiber_contact as m
    g,a,b=rods(.0032,True)
    c=solver(g,a,b)
    with monkeypatch.context() as patch:
        patch.setattr(m,'MAX_PANEL_SCANS',1)
        with pytest.raises(ValueError,match='graph panel-scan budget'):
            c.evaluate()
    with monkeypatch.context() as patch:
        patch.setattr(m,'MAX_QUADRATURE_SAMPLES',1)
        with pytest.raises(ValueError,match='graph quadrature budget'):
            c.evaluate()

def test_refuses_curved_or_shared_graph_partitions_and_invalid_parameters():
    g,a,b=rods(.0031,False)
    with pytest.raises(ValueError,match='partition'):
        solver(g,a,a)
    with pytest.raises(ValueError,match='quadrature_order'):
        solver(g,a,b,quadrature_order=8.0)
    g.edges[b[0]].internal_points=np.array([[0.,.0001,.0031]])
    with pytest.raises(ValueError,match='straight'):
        solver(g,a,b)
    g.edges[b[0]].internal_points=None
    g.edges[b[0]].node_i=g.edges[a[0]].node_i
    with pytest.raises(ValueError,match='must not share'):
        solver(g,a,b)


def test_grazing_zero_samples_do_not_certify_absence_of_interaction():
    g,a,b=rods(.004-1e-10,True)
    for order in (8,12):
        r=solver(g,a,b,quadrature_order=order).evaluate()
        assert .004-1e-10 < _R+_S
        assert r.candidate_pairs==1 and r.zero_sampled_energy_candidates==1
        assert r.energy_J==0 and not r.forces_N.any()


def test_centerline_crossing_is_soft_not_a_hard_collision():
    g,a,b=rods(0.,True)
    r=solver(g,a,b,w=0.).evaluate()
    assert r.repulsive_energy_J>0 and np.isfinite(r.forces_N).all()
    # A symmetric coincidence gives no relative rigid-body push to untangle it.
    assert np.max(abs(r.forces_N[:2].sum(axis=0)))<1e-14
    assert np.max(abs(r.forces_N[2:].sum(axis=0)))<1e-14
