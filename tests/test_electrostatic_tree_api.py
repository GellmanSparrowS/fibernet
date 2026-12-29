import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.electrostatics import (
    GroundedPlanarCollector,PrescribedChargeSheet,evaluate_electrostatic_loads,
    ElectrostaticApproximationDiagnostics,
)
from fibernet.sim._electrostatic_pairs import interactions
from fibernet.sim._electrostatic_collector import EPS0

def fixture(n,unit="m",reverse=False,rotate=False):
    rng=np.random.default_rng(4);side=int(np.ceil(n**(1/3)));idx=np.arange(n)
    mid=(np.column_stack(np.unravel_index(idx,(side,side,side)))+rng.uniform(-.08,.08,(n,3)))*.001
    mid[:,2]+=.0005;d=rng.normal(size=(n,3));d/=np.linalg.norm(d,axis=1)[:,None];L=rng.uniform(.12e-3,.3e-3,n)
    xyz=np.stack((mid-.5*L[:,None]*d,mid+.5*L[:,None]*d),axis=1)
    Q=np.eye(3)
    if rotate:
        from scipy.spatial.transform import Rotation
        Q=Rotation.from_rotvec([.3,-.2,.1]).as_matrix();xyz=xyz@Q.T+[.002,-.001,.004]
    scale=1. if unit=="m" else 1e-6
    g=StructureGraph(dimension=3,tolerance=1e-12/scale);g._next_node_id=2**55+91;g._next_edge_id=2**56+37
    charges={};parents={};charge=rng.uniform(.5e-12,1.5e-12,n)*np.where(idx%4==0,-1,1)
    for i,p in enumerate(xyz):
        a,b=[g.add_node(x/scale,merge=False) for x in p];e=g.add_edge(a,b,radius=20e-6/scale);charges[e]=float(charge[i]);parents[e]=int(2**64+i//3)
    if reverse:
        data=g.to_dict();data['nodes'].reverse();data['edges'].reverse();g=StructureGraph.from_dict(data);charges=dict(reversed(list(charges.items())))
    return g,charges,parents,xyz,Q

def test_defaults_and_explicit_large_path():
    g,q,parents,xyz,_=fixture(512);before=g.to_dict()
    with pytest.raises(ValueError,match='128'):evaluate_electrostatic_loads(g,q,parents,length_unit='m')
    r=evaluate_electrostatic_loads(g,q,parents,length_unit='m',approximation_opening_angle=.45)
    assert isinstance(r.approximation,ElectrostaticApproximationDiagnostics) and not r.forces_N.flags.writeable and g.to_dict()==before and min(r.node_ids)>2**53
    order=sorted(q);k=1/(4*np.pi*EPS0)
    F,U,*_=interactions(xyz.reshape(-1,3),np.arange(1024).reshape(-1,2),np.array([q[i] for i in order]),np.full(512,20e-6),[parents[i] for i in order],k)
    assert np.linalg.norm(r.forces_N-F)/np.linalg.norm(F)<.002
    assert abs(r.potential_J-U)<=r.approximation.far_field_energy_error_bound_J+abs(U)*1e-12
    assert np.linalg.norm(r.forces_N.sum(0))<1e-10*np.linalg.norm(r.forces_N)
    assert r.approximation.exact_line_pairs+r.approximation.approximate_line_pairs<512*511//2

def test_small_default_result_and_grounded_approximation():
    g,q,parents,xyz,_=fixture(64)
    collector=GroundedPlanarCollector()
    r=evaluate_electrostatic_loads(g,q,parents,length_unit='m',collector=collector)
    a=evaluate_electrostatic_loads(g,q,parents,length_unit='m',collector=collector,approximation_opening_angle=.45)
    from dataclasses import fields,asdict
    from fibernet.sim.electrostatics import ElectrostaticLoads
    assert type(r) is ElectrostaticLoads and isinstance(a,ElectrostaticLoads)
    assert tuple(x.name for x in fields(r))==('node_ids','forces_N','potential_J','collector_reaction_N')
    assert 'approximation' not in asdict(r)
    assert r.approximation is None and a.approximation is not None
    assert np.linalg.norm(a.forces_N-r.forces_N)/np.linalg.norm(r.forces_N)<.01
    assert np.linalg.norm(a.forces_N.sum(0)+a.collector_reaction_N)<1e-18
    assert not a.collector_reaction_N.flags.writeable

def test_units_id_permutation_and_rotation():
    a,q,f,_,_=fixture(128);b,qb,fb,_,Q=fixture(128,unit='um',reverse=True,rotate=True)
    r=evaluate_electrostatic_loads(a,q,f,length_unit='m',approximation_opening_angle=.45)
    s=evaluate_electrostatic_loads(b,qb,fb,length_unit='um',approximation_opening_angle=.45)
    assert r.node_ids==s.node_ids
    assert np.linalg.norm(r.forces_N@Q.T-s.forces_N)/np.linalg.norm(r.forces_N)<1e-10
    assert abs(r.potential_J-s.potential_J)<1e-10*abs(r.potential_J)

def test_invalid_approximation_scope_and_empty():
    g,q,f,_,_=fixture(4)
    for angle in (True,0.,.9,float('nan')):
        with pytest.raises(ValueError):evaluate_electrostatic_loads(g,q,f,length_unit='m',approximation_opening_angle=angle)
    for collector in (PrescribedChargeSheet(-.01,.01,1e-8),GroundedPlanarCollector(.001,2.)):
        with pytest.raises(ValueError):evaluate_electrostatic_loads(g,q,f,length_unit='m',collector=collector,approximation_opening_angle=.45)
    with pytest.raises(ValueError):evaluate_electrostatic_loads(g,{}, {},length_unit='m',collector=GroundedPlanarCollector(0.,10.),approximation_opening_angle=.45)
    r=evaluate_electrostatic_loads(g,{}, {},length_unit='m',approximation_opening_angle=.45)
    assert r.potential_J==0 and not r.forces_N.any() and r.approximation.exact_line_pairs==0

def test_work_guard_and_overlap(monkeypatch):
    from fibernet.sim import _electrostatic_tree as t
    g,q,f,_,_=fixture(16)
    monkeypatch.setattr(t,'_MAX_VISITS',0)
    with pytest.raises(ValueError,match='work|budget'):evaluate_electrostatic_loads(g,q,f,length_unit='m',approximation_opening_angle=.45)
    monkeypatch.setattr(t,'_MAX_VISITS',1000)
    e=sorted(g.edges);a=g.edges[e[0]];b=g.edges[e[4]]
    g.nodes[b.node_i].position=g.nodes[a.node_i].position.copy();g.nodes[b.node_j].position=g.nodes[a.node_j].position.copy()
    with pytest.raises(ValueError,match='overlap'):evaluate_electrostatic_loads(g,q,f,length_unit='m',approximation_opening_angle=.45)


def test_prescribed_sheet_approximate_matches_direct_and_work_budget(monkeypatch):
    from fibernet.sim import _electrostatic_sheet_batch as sb
    g,q,f,_,_=fixture(64);collector=PrescribedChargeSheet(.01,.01,1e-7)
    d=evaluate_electrostatic_loads(g,q,f,length_unit='m',collector=collector)
    a=evaluate_electrostatic_loads(g,q,f,length_unit='m',collector=collector,approximation_opening_angle=.45)
    assert np.linalg.norm(d.forces_N-a.forces_N)/np.linalg.norm(d.forces_N)<.01
    assert abs(d.potential_J-a.potential_J)/abs(d.potential_J)<.01
    assert a.approximation.collector_adaptive_segments+a.approximation.collector_quadrature_segments==64
    assert np.linalg.norm(a.forces_N.sum(0)+a.collector_reaction_N)<1e-18
    # Explicit near-height segment requires adaptive integration; guard
    # must reject before entering the expensive integrator.
    x=np.array([[0.,0.,1e-6],[1e-3,0.,1e-6]]);e=np.array([[0,1]])
    monkeypatch.setattr(sb,'_MAX_ADAPTIVE_SHEET_SEGMENTS',0)
    with pytest.raises(ValueError,match='budget'):sb.sheet_load_batch(x,e,np.array([1e-12]),np.array([.5e-6]),(.01,.01),1e-7)

def test_prepared_plan_energy_gradient_and_guards():
    from fibernet.sim.electrostatics import prepare_electrostatic_loads
    g,q,f,xyz,_=fixture(128)
    plan=prepare_electrostatic_loads(g,q,f,length_unit='m',collector=GroundedPlanarCollector())
    r=plan.evaluate(g);x=np.array([g.nodes[k].position.copy() for k in r.node_ids])
    rng=np.random.default_rng(41);d=rng.normal(size=x.shape);d/=np.linalg.norm(d);h=1e-7
    def at(z):
        for i,v in zip(r.node_ids,z):g.nodes[i].position=v.copy()
        return plan.evaluate(g)
    p=at(x+h*d);m=at(x-h*d);fd=-(p.potential_J-m.potential_J)/(2*h);expected=np.sum(r.forces_N*d)
    assert abs(fd-expected)/np.linalg.norm(r.forces_N)<1e-7
    at(x)
    # Material properties used by the plan cannot silently change.
    e=g.edges[sorted(q)[0]];e.radius*=1.1
    with pytest.raises(ValueError,match='identity changed'):plan.evaluate(g)

def test_prepared_plan_no_implicit_regrouping():
    from fibernet.sim.electrostatics import prepare_electrostatic_loads
    g,q,f,xyz,_=fixture(64);plan=prepare_electrostatic_loads(g,q,f,length_unit='m');r=plan.evaluate(g)
    # One physical fiber moved onto an unrelated one; frozen guard must refuse.
    e=sorted(q);a=g.edges[e[0]];b=g.edges[e[4]]
    g.nodes[b.node_i].position=g.nodes[a.node_i].position.copy();g.nodes[b.node_j].position=g.nodes[a.node_j].position.copy()
    with pytest.raises(ValueError,match='reprepare|geometry'):plan.evaluate(g)


def test_electrostatic_public_annotations_resolve():
    from typing import get_type_hints
    from fibernet.sim.electrostatics import prepare_electrostatic_loads,PreparedElectrostaticLoads
    assert get_type_hints(prepare_electrostatic_loads)['return'] is PreparedElectrostaticLoads


def test_prepared_prescribed_sheet_energy_gradient():
    from fibernet.sim.electrostatics import prepare_electrostatic_loads
    g,q,f,xyz,_=fixture(64)
    collector=PrescribedChargeSheet(.01,.01,-1e-7)
    plan=prepare_electrostatic_loads(g,q,f,length_unit='m',collector=collector)
    a=plan.evaluate(g);x=np.array([g.nodes[k].position.copy() for k in a.node_ids]);d=np.random.default_rng(4).normal(size=x.shape);d/=np.linalg.norm(d);h=1e-7
    for k,pos in zip(a.node_ids,x+h*d):g.nodes[k].position=pos.copy()
    up=plan.evaluate(g).potential_J
    for k,pos in zip(a.node_ids,x-h*d):g.nodes[k].position=pos.copy()
    um=plan.evaluate(g).potential_J
    fd=-(up-um)/(2*h);expected=np.sum(a.forces_N*d)
    assert abs(fd-expected)/np.linalg.norm(a.forces_N)<1e-7
    assert a.approximation.collector_quadrature_segments+a.approximation.collector_adaptive_segments==64


def test_prepared_reference_cache_is_immutable_and_not_stale():
    from fibernet.sim.electrostatics import prepare_electrostatic_loads
    g,q,f,xyz,_=fixture(16);plan=prepare_electrostatic_loads(g,q,f,length_unit='m')
    a=plan.evaluate(g);b=plan.evaluate(g)
    assert a is b
    with pytest.raises(ValueError):a.forces_N.flags.writeable=True
    with pytest.raises(ValueError):a.collector_reaction_N.flags.writeable=True
    node=g.nodes[a.node_ids[0]];node.position=node.position+np.array([1e-7,0,0])
    c=plan.evaluate(g)
    assert c is not a and not np.array_equal(c.forces_N,a.forces_N)


def test_masked_node_never_silently_uses_background():
    from fibernet.sim.electrostatics import prepare_electrostatic_loads
    g,q,p,_,_=fixture(4);plan=prepare_electrostatic_loads(g,q,p,length_unit='m')
    key=sorted(g.nodes)[0];g.nodes[key].position=np.ma.array(g.nodes[key].position,mask=[1,0,0])
    assert np.ma.isMaskedArray(g.nodes[key].position)
    for kw in ({},{'approximation_opening_angle':.45}):
        with pytest.raises(ValueError,match='masked'):evaluate_electrostatic_loads(g,q,p,length_unit='m',**kw)
    with pytest.raises(ValueError,match='masked'):plan.evaluate(g)
