"""Check paired-junction energy and topology via the actual sphere integrator."""
import numpy as np
import pytest
from fibernet import StructureGraph
from fibernet.sim.fiber_adhesion import BilinearPointJunction, simulate_fiber_sphere_adhesion


def fixture():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    a=g.add_node((0.,0.,0.))
    b=g.add_node((.004,0.,0.))
    c=g.add_node((0.,0.,0.),merge=False)
    d=g.add_node((-.004,0.,0.))
    g.add_edge(a,b,radius=.00005);g.add_edge(c,d,radius=.00005)
    args=dict(nodal_masses_kg=dict.fromkeys(g.nodes,1e-6),fixed_node_ids=(),axial_EA_N=.001,
              sphere_center_m=(0.,0.,.05),sphere_velocity_m_per_s=(0.,0.,0.),
              sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=137.,
              work_per_length_J_per_m=0.,interaction_range_m=.0004,time_step_s=2e-7,
              steps=1000,save_every=10,
              nodal_velocities_m_per_s={i:(0.,0.,.1 if i in (a,b) else -.1) for i in g.nodes})
    return g,a,b,c,d,args


def test_bond_break_integrated_energy_and_unchanged_graph():
    g,a,b,c,d,args=fixture()
    law=BilinearPointJunction(100.,3e-5,6e-11)
    original=np.array([n.position for n in g.nodes.values()])
    result=simulate_fiber_sphere_adhesion(g,**args,junction_pairs=((a,c),),junction_material=law)
    assert result.junction_pairs==((a,c),)
    (k,)=result.junction_failure_steps
    losses=result.junction_energy_J[:,1]
    assert 0<k<args["steps"] and losses[k]==law.fracture_work_J
    assert np.all(losses[k:]==law.fracture_work_J)
    assert np.all(np.diff(losses)>=0)
    assert np.all(result.junction_energy_J[k:,0]==0.)
    import math

    ledger = result.energy_ledger_J
    np.testing.assert_array_equal(ledger, [math.fsum((total, *joint)) for total, joint in
                                           zip(result.energy_J[:, 3], result.junction_energy_J)])
    np.testing.assert_allclose(ledger,ledger[0],rtol=1e-4,atol=0)
    np.testing.assert_array_equal([n.position for n in g.nodes.values()],original)
    assert not result.junction_energy_J.flags.writeable and not result.junction_failure_steps.flags.writeable

def test_reject_incompatible_pairs_and_dt():
    g,a,b,c,d,args=fixture()
    law=BilinearPointJunction(100.,3e-5,6e-11)
    for pairs,why in [(((a,b),),"coincident"),(((a,c),(c,a)),"duplicate"),(((a,a),),"different"),(((a,50),),"different")]:
        with pytest.raises(ValueError,match=why):
            simulate_fiber_sphere_adhesion(g,**args,junction_pairs=pairs,junction_material=law)
    with pytest.raises(ValueError,match="preflight"):
        simulate_fiber_sphere_adhesion(g,**{**args,"time_step_s":1e-4},junction_pairs=((a,c),),junction_material=law)


def test_refuse_skipping_cohesive_softening_range():
    g,a,b,c,d,args=fixture()
    law=BilinearPointJunction(100.,3e-5,4.8e-12)
    with pytest.raises(ValueError,match="junction softening advance"):
        simulate_fiber_sphere_adhesion(g,**args,junction_pairs=((a,c),),junction_material=law)



def test_separable_benchmark_retains_original_physical_edges():
    from fibernet.examples.fiber_adhesion_web import build_web
    from fibernet.examples.fiber_junction_web import build_separable_web

    src, _, src_masses = build_web()
    g, anchors, mass, pairs, spiral = build_separable_web()
    assert (g.num_nodes, g.num_edges, len(pairs), len(anchors)) == (994, 992, 97, 16)
    assert len(set(a for p in pairs for a in p)) == 194
    assert set(anchors).isdisjoint(a for pair in pairs for a in pair)
    assert all(a != b and np.array_equal(g.nodes[a].position,g.nodes[b].position) for a,b in pairs)
    assert spiral == src.metadata["spiral_edge_ids"]
    for k,e in g.edges.items():
        old = src.edges[k]
        for i,j in zip((e.node_i,e.node_j),(old.node_i,old.node_j)):
            np.testing.assert_array_equal(g.nodes[i].position,src.nodes[j].position)
        assert e.radius == old.radius
    assert sum(mass.values()) == pytest.approx(sum(src_masses.values()),rel=1e-13,abs=0)


def _boosted_junction_case(speed, boost, dt, horizon, *, axial_EA=.001):
    graph, a, b, c, d, args = fixture()
    args.update(time_step_s=dt, steps=int(horizon/dt), save_every=100,
                axial_EA_N=axial_EA)
    args['nodal_velocities_m_per_s'] = {
        i: (boost, 0., speed if i in (a,b) else -speed) for i in graph.nodes}
    args['sphere_velocity_m_per_s'] = (boost, 0., 0.)
    return simulate_fiber_sphere_adhesion(
        graph, **args, junction_pairs=((a,c),),
        junction_material=BilinearPointJunction(100.,3e-5,6e-11))


@pytest.mark.parametrize('boost', [0., .9])
def test_uniform_drift_cannot_hide_coarse_internal_energy_error(boost):
    # Previously unboosted rejected, boosted accepted despite identical
    # relative dynamics. Fine integration remains admitted in either frame.
    with pytest.raises(ValueError, match='contact energy drift'):
        _boosted_junction_case(.005, boost, 1e-5, .0006)
    fine = _boosted_junction_case(.005, boost, 3e-6, .0006)
    assert fine.junction_failure_steps[0] == -1


def test_near_threshold_coarse_false_fracture_is_refused_in_both_frames():
    # Weak axial members nearly isolate the relative-motion pair.
    # Initial local relative kinetic energy is 0.995**2 of Gc; fine
    # independent refinements retain the bond. This is not a universal
    # theoretical threshold for a coupled network.
    speed = .995*np.sqrt(6e-11/1e-6)
    for boost in (0., .9):
        with pytest.raises(ValueError, match='junction local work defect'):
            _boosted_junction_case(speed, boost, 2.4e-5, .002, axial_EA=1e-9)
    references = [_boosted_junction_case(speed, boost, dt, .002, axial_EA=1e-9)
                  for dt in (1e-6,5e-7) for boost in (0.,.9)]
    for result in references:
        assert result.junction_failure_steps[0] == -1
        assert result.junction_energy_J[:,1].max() < 6e-11
    # Same dt, two frames: irreversible energy is frame independent.
    for first, second in zip(references[::2], references[1::2]):
        np.testing.assert_allclose(first.junction_energy_J, second.junction_energy_J,
                                   rtol=1e-9, atol=1e-20)
    assert references[0].junction_energy_J[:,1].max() == pytest.approx(
        references[2].junction_energy_J[:,1].max(), rel=.001)
