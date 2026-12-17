"""Use the original sphere timestepper to verify retained tips and fracture work."""
import numpy as np
from fibernet import StructureGraph
from fibernet.sim.affine_sphere_contact import ContactRefusal, evaluate_affine_segment
from fibernet.sim.fiber_adhesion import BilinearPointJunction,simulate_fiber_sphere_adhesion
from fibernet.sim.fiber_strand import split_straight_spans


def test_body_seam_rupture_retains_both_physical_segments():
    b=StructureGraph(dimension=3,tolerance=1e-12)
    left,right=[b.add_node((x,0.,0.)) for x in (-.004,.004)]
    old=b.add_edge(left,right,radius=.00005)
    g,(site,)=split_straight_spans(b,{old:.5})
    law=BilinearPointJunction(100.,3e-5,6e-11)
    r=simulate_fiber_sphere_adhesion(g,nodal_masses_kg=dict.fromkeys(g.nodes,1e-6),
       fixed_node_ids=(),axial_EA_N=.001,sphere_center_m=(0.,0.,.05),
       sphere_velocity_m_per_s=(0.,0.,0.),sphere_mass_kg=1e-6,sphere_radius_m=.001,
       contact_kappa_N_per_m2=137.,work_per_length_J_per_m=0.,interaction_range_m=.0004,
       time_step_s=2e-7,steps=1400,save_every=1,
       body_seam_stencils=(site.stencil,),body_seam_material=law,
       nodal_velocities_m_per_s={i:((-.1 if i in site.stencil[:2] else .1),0.,0.) for i in g.nodes})
    assert r.edge_ids==site.physical_edges and r.junction_energy_J is None
    k=int(r.body_seam_failure_steps[0]); assert 0<k<1400
    assert np.all(r.body_seam_energy_J[k:,1]==law.fracture_work_J)
    assert np.all(r.body_seam_energy_J[k:,0]==0.)
    import math

    ledger = r.energy_ledger_J
    np.testing.assert_array_equal(ledger, [math.fsum((total, *seam)) for total, seam in
                                           zip(r.energy_J[:, 3], r.body_seam_energy_J)])
    np.testing.assert_allclose(ledger,ledger[0],rtol=1e-4,atol=0)
    tip_l,tip_r=[r.node_ids.index(i) for i in site.stencil[1:3]]
    assert r.fiber_positions_m[-1,tip_r,0]-r.fiber_positions_m[-1,tip_l,0]>law.failure_m


def test_topology_guard_rejects_bypass_and_overlapping_interface():
    import pytest
    from fibernet.sim._cohesive_strand import BodySeams

    graph = StructureGraph(dimension=3, tolerance=1e-12)
    l, r = [graph.add_node((x, 0., 0.)) for x in (-.004, .004)]
    base = graph.add_edge(l, r, radius=.00005)
    graph, (site,) = split_straight_spans(graph, {base: .5})
    l, a, b, r = site.stencil
    law = BilinearPointJunction(100., 3e-5, 6e-11)

    def validate(stencil, junctions=()):
        x = np.array([n.position for n in graph.nodes.values()])
        row = {i: k for k, i in enumerate(graph.nodes)}
        return BodySeams((stencil,), row, x, law, .38, 1., graph, junctions)

    assert validate(site.stencil, ((l, r),)).stencils == (site.stencil,)
    with pytest.raises(ValueError, match='shared'):
        validate(site.stencil, ((a, b),))
    with pytest.raises(ValueError, match='one physical edge'):
        validate((r, a, b, l))
    graph.add_edge(a, b, radius=.00005)
    with pytest.raises(ValueError, match='one physical edge'):
        validate(site.stencil)


def test_refuses_inversion_hidden_between_valid_verlet_endpoints():
    import pytest

    g=StructureGraph(dimension=3,tolerance=1e-12)
    l,r=[g.add_node((x,0.,0.)) for x in (-1e-6,1e-6)]
    e=g.add_edge(l,r,radius=1e-8)
    g,(site,)=split_straight_spans(g,{e:.5})
    l,a,b,r=site.stencil
    with pytest.raises(ValueError, match="collapses during drift"):
        simulate_fiber_sphere_adhesion(
            g,nodal_masses_kg=dict.fromkeys(g.nodes,1.),
            fixed_node_ids=(a,b),axial_EA_N=1e-9,
            sphere_center_m=(0.,0.,.05),sphere_velocity_m_per_s=(0.,0.,0.),
            sphere_mass_kg=1.,sphere_radius_m=.001,
            contact_kappa_N_per_m2=137.,work_per_length_J_per_m=0.,
            interaction_range_m=.0004,time_step_s=.001,steps=1,save_every=1,
            body_seam_stencils=(site.stencil,),
            body_seam_material=BilinearPointJunction(.001,1e-9,5e-15),
            nodal_velocities_m_per_s={l:(.004,0.,0.),r:(-.004,0.,0.),
                                    a:(0.,0.,0.),b:(0.,0.,0.)},
        )


def test_strand_example_depth_and_method_are_explicit(monkeypatch, tmp_path):
    import pytest
    from fibernet.examples import fiber_strand_web as example

    output = tmp_path / "trajectory"
    with pytest.raises(ValueError, match="requires"):
        example.run(output, duration_s=.018, time_step_s=.75e-6)
    with pytest.raises(ValueError, match="checked_gauss"):
        example.run(output, contact_integration="arbitrary")
    assert not output.exists()
    g, pins, mass, pairs, seams = example.build_strand_web()
    assert g.num_nodes == 1090 and len(pairs) == 97 and len(seams) == 48

    class StagedStop(Exception):
        pass

    def capture(*args, **kwargs):
        assert kwargs["steps"] == 12000
        assert kwargs["contact_integration"] == "checked_gauss"
        assert kwargs["work_per_length_J_per_m"] == 1e-6
        raise StagedStop

    monkeypatch.setattr(example, "simulate_fiber_sphere_adhesion", capture)
    with pytest.raises(StagedStop):
        example.run(output, duration_s=.018, contact_integration="checked_gauss", coating="uniform-high")
    assert not output.exists()


def test_matched_coating_partitions_lengths_and_inherits_both_seam_halves():
    import math
    from fibernet.examples import fiber_strand_web as example
    from fibernet.examples.fiber_junction_web import build_separable_web

    g, _, _, _, seams, spiral = example._build_strand_web()
    i = example._matched_coating(g, spiral, "spiral-matched")
    j = example._matched_coating(g, spiral, "radial-matched")
    assert set(i[0]).isdisjoint(j[0])
    assert set(i[0]).union(j[0]) == set(g.edges)
    def length(e):
        edge=g.edges[e]
        return float(np.linalg.norm(g.nodes[edge.node_i].position - g.nodes[edge.node_j].position))
    uniform=math.fsum(length(e) for e in g.edges)*example.WORK["uniform-low"]
    for field,budget,work in (i,j):
        assert budget == uniform
        assert set(field.values()) == {work}
        assert math.isclose(math.fsum(length(e)*w for e,w in field.items()), uniform, rel_tol=3e-16)
    original_spiral=set(build_separable_web()[4])
    for s in seams:
        expected=i[0] if s.parent_edge_id in original_spiral else j[0]
        assert all(e in expected for e in s.physical_edges)


def test_strand_example_passes_optional_cohesive_force(monkeypatch,tmp_path):
    import pytest
    from fibernet.examples import fiber_strand_web as example
    seen=[]
    class StagedStop(Exception):
        pass
    def capture(*args,**kwargs):
        seen.append(kwargs["record_cohesive_force"])
        raise StagedStop
    monkeypatch.setattr(example,"simulate_fiber_sphere_adhesion",capture)
    output=tmp_path/"trajectory"
    with pytest.raises(StagedStop):
        example.run(output)
    with pytest.raises(StagedStop):
        example.run(output,record_cohesive_force=True)
    assert seen==[False,True] and not output.exists()


def _coincident_shallow_contact_graph(n,fracture):
    b=2**54
    g=StructureGraph.from_dict({'dimension':3,'tolerance':1e-12,
         'nodes':[{'id':b,'position':[0.,0.,0.]}]+[{'id':b+2*i+1,'position':[.004*np.cos(t),.004*np.sin(t),0.]}
            for i,t in enumerate(2*np.pi*np.arange(n)/n)],
         'edges':[{'id':b+1000+i,'node_i':b,'node_j':b+2*i+1,'radius':5e-5} for i in range(n)]})
    g,seams=split_straight_spans(g,{b+1000:.5}) if fracture else (g,())
    return g,seams

def _run_coincident_shallow_contact(n, fracture, outward, *,
                                    route="reference", steps=1, speed=None):
    g,seams=_coincident_shallow_contact_graph(n,fracture)
    center=[0.,0.,.00105-.4e-9]
    extra={} if not fracture else dict(body_seam_stencils=tuple(s.stencil for s in seams),
         body_seam_material=BilinearPointJunction(1.5,3e-6,2e-11))
    speed = (.002 if outward else 0.) if speed is None else speed
    cfg=dict(nodal_masses_kg=dict.fromkeys(g.nodes,1e-7),fixed_node_ids=tuple(g.nodes),
       axial_EA_N=.001,sphere_center_m=center,sphere_velocity_m_per_s=(0., 0., speed),
       sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=2192.,
       work_per_length_J_per_m=0.,interaction_range_m=.0004,time_step_s=1e-6,
       steps=steps, save_every=1, contact_integration=route, **extra)
    out = simulate_fiber_sphere_adhesion(g, **cfg)
    expected = []
    for trial_center in out.sphere_centers_m:
        contributions = []
        for e in g.edges.values():
            a = np.asarray(g.nodes[e.node_i].position)
            b = np.asarray(g.nodes[e.node_j].position)
            reference = evaluate_affine_segment(
                a, b, trial_center, sphere_radius=.001, fiber_radius=e.radius,
                kappa=2192., reference_length=np.linalg.norm(b-a),
            )
            contributions.append(reference.sphere_force)
        expected.append(np.sum(contributions, axis=0))
    expected = np.asarray(expected)
    np.testing.assert_allclose(out.sphere_contact_force_N, expected, atol=1e-25, rtol=1e-13)
    assert np.all(expected[:-1, 2] > 0.) and np.all(expected[-1] == 0.)
    impulse = 1e-6 * (.5 * (expected[0] + expected[-1]) + expected[1:-1].sum(axis=0))
    np.testing.assert_allclose(out.sphere_velocities_m_per_s[-1],
                               [0., 0., speed] + impulse / 1e-6, rtol=0., atol=1e-18)

def test_dry_strand_seam_allows_a_bounded_shallow_contact_burst():
    for route in ("reference", "checked_gauss"):
        _run_coincident_shallow_contact(12, True, True, route=route)


def test_dry_strand_reference_work_allows_exact_cumulative_limit():
    # Twelve shallow spokes at each of the first two states, then clear.
    # The exact work count equals 8 * (2 + 1), not above it.
    _run_coincident_shallow_contact(12, True, True, steps=2, speed=.00025)


def test_dry_strand_reference_work_limits_refuse_the_whole_trajectory():
    import pytest

    for count, fracture, outward, message in (
        (12, False, True, '12 > 8'),
        (33, True, True, '33 > 32'),
        (12, True, False, 'cumulative fracture contact reference budget'),
    ):
        with pytest.raises(ContactRefusal, match=message):
            _run_coincident_shallow_contact(count, fracture, outward)
