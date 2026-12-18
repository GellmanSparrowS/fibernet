import pytest
import numpy as np
from fibernet import StructureGraph
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion as sim

def fixture():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    A,B=(g.add_node((s,0.,0.)) for s in (-.00075,.00075))
    e=tuple(g.add_edge(A,B,radius=5e-5,allow_parallel=True) for _ in range(2))
    d=dict(nodal_masses_kg={A:1e-7,B:1e-7},fixed_node_ids=(A,B), axial_EA_N=.001,
        sphere_center_m=(8e-5,0.,.00107),sphere_velocity_m_per_s=(0.,0.,-.025),
        sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=1e-7,interaction_range_m=.0004,
        time_step_s=2e-6,steps=32,save_every=8)
    return g,e,d

def equal(a,b):
    for p in ('sphere_centers_m','sphere_velocities_m_per_s','sphere_contact_force_N','energy_J','fiber_dissipation_J'):
        np.testing.assert_array_equal(getattr(a,p),getattr(b,p))

@pytest.mark.parametrize('mode',('reference','checked_gauss'))
@pytest.mark.parametrize('w',(0.,1e-7))
def test_uniform_legacy_bit_exact(w,mode):
    g,e,d=fixture()
    mapped=sim(g,edge_work_overrides_J_per_m=dict.fromkeys(e,w),contact_integration=mode,**d)
    d['work_per_length_J_per_m']=w
    old=sim(g,contact_integration=mode,**d)
    equal(old,mapped)
    assert old.contact_evaluation_counts==mapped.contact_evaluation_counts

def test_mixed_parallel_edges_match_checked_quadrature_and_half_work():
    g,e,d=fixture()
    mixed=sim(g,edge_work_overrides_J_per_m={e[0]:0.},**d)
    guarded=sim(g,edge_work_overrides_J_per_m={e[0]:0.},contact_integration='checked_gauss',**d)
    assert guarded.contact_evaluation_counts==(('guarded-gauss',33),)
    np.testing.assert_allclose(mixed.minimum_coated_surface_gap_m, guarded.minimum_coated_surface_gap_m,
                               atol=1e-17, rtol=1e-12)
    d['work_per_length_J_per_m']=.5e-7
    half=sim(g,**d)
    for p in ('sphere_centers_m','sphere_velocities_m_per_s','sphere_contact_force_N','energy_J'):
        np.testing.assert_allclose(getattr(mixed,p),getattr(half,p),atol=1e-17,rtol=1e-12)
        np.testing.assert_allclose(getattr(mixed,p),getattr(guarded,p),atol=1e-17,rtol=1e-12)
    assert abs(mixed.energy_J[-1,3]-mixed.energy_J[0,3])<1e-15

@pytest.mark.parametrize('mapping,cls',(({999:0.},ValueError),({True:0.},ValueError),({0:float('nan')},ValueError),({0:-1.},ValueError),('bad',TypeError)))
def test_reject_bad_fields(mapping,cls):
    g,_,d=fixture()
    with pytest.raises(cls):sim(g,edge_work_overrides_J_per_m=mapping,**d)


def test_coated_geometric_gap_tracks_only_positive_effective_work():
    g, edges, d = fixture()
    d.update(sphere_center_m=(0.,0.,.00104), sphere_velocity_m_per_s=(0.,0.,0.),
             steps=8, save_every=8)
    ends = [g.add_node((x,0.,-.00032)) for x in (-.00075,.00075)]
    offset = g.add_edge(*ends, radius=5e-5)
    d['nodal_masses_kg'].update(dict.fromkeys(ends,1e-7))
    d['fixed_node_ids'] = (*d['fixed_node_ids'], *ends)
    r = sim(g, **d, edge_work_overrides_J_per_m=dict.fromkeys(edges,0.))
    z = r.sphere_centers_m[:,2]
    np.testing.assert_allclose(r.minimum_surface_gap_m, z-.00105, rtol=0., atol=1e-18)
    np.testing.assert_allclose(r.minimum_coated_surface_gap_m, z-.00073, rtol=0., atol=1e-18)
    assert r.minimum_surface_gap_m[0] < 0. < r.minimum_coated_surface_gap_m[0] < .0004
    assert r.minimum_coated_surface_gap_m.shape == (9,)
    with pytest.raises(ValueError):
        r.minimum_coated_surface_gap_m.setflags(write=True)
    dry = sim(g, **d, edge_work_overrides_J_per_m=dict.fromkeys((*edges,offset),0.))
    assert dry.minimum_coated_surface_gap_m is None


@pytest.mark.parametrize('mode',('reference','checked_gauss'))
def test_uniform_coated_gap_matches_full_network_gap(mode):
    g, _, d = fixture()
    r = sim(g, **d, contact_integration=mode)
    np.testing.assert_array_equal(r.minimum_coated_surface_gap_m, r.minimum_surface_gap_m)



def test_small_positive_work_uses_mixed_reference_fallback():
    g,e,d=fixture()
    field={e[0]:1e-13}
    native=sim(g,edge_work_overrides_J_per_m=field,**d)
    checked=sim(g,edge_work_overrides_J_per_m=field,contact_integration='checked_gauss',**d)
    assert checked.contact_evaluation_counts==(('native:static-domain',33),)
    equal(native,checked)


def test_uncoated_edge_outside_overlap_is_not_in_cohesive_support():
    g,edges,d=fixture()
    d.update(sphere_center_m=(0.,0.,.00115),sphere_velocity_m_per_s=(0.,0.,0.),steps=8)
    ends=[g.add_node((x,0.,-.0006)) for x in (-.00075,.00075)]
    g.add_edge(*ends,radius=5e-5)
    d['nodal_masses_kg'].update(dict.fromkeys(ends,1e-7))
    d['fixed_node_ids']=(*d['fixed_node_ids'],*ends)
    field=dict.fromkeys(edges,0.)
    checked=sim(g,**d,edge_work_overrides_J_per_m=field,contact_integration='checked_gauss')
    native=sim(g,**d,edge_work_overrides_J_per_m=field)
    assert checked.contact_evaluation_counts==(('proven-zero',9),)
    assert checked.minimum_surface_gap_m[0]<.0004<checked.minimum_coated_surface_gap_m[0]
    assert np.all(checked.sphere_contact_force_N==0.)
    equal(native,checked)


def test_mixed_two_positive_work_values_without_dry_edges():
    g,e,d=fixture()
    field={e[0]:2e-7}
    native=sim(g,edge_work_overrides_J_per_m=field,**d)
    checked=sim(g,edge_work_overrides_J_per_m=field,contact_integration='checked_gauss',**d)
    assert checked.contact_evaluation_counts==(('guarded-gauss',33),)
    np.testing.assert_allclose(checked.sphere_contact_force_N,native.sphere_contact_force_N,
                               atol=1e-17,rtol=1e-12)


def test_tangent_dry_edge_does_not_skip_an_active_coated_neighbor():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    radius,fiber=2.**-10,2.**-14
    rows=[tuple(g.add_node((x,0.,z)) for x in (-.00075,.00075))
          for z in (0.,-.00012)]
    dry,coated=[g.add_edge(*pair,radius=fiber) for pair in rows]
    nodes=(*rows[0],*rows[1])
    d=dict(nodal_masses_kg=dict.fromkeys(nodes,1e-7),fixed_node_ids=nodes,
        axial_EA_N=.001,sphere_center_m=(0.,0.,radius+fiber),
        sphere_velocity_m_per_s=(0.,0.,0.),sphere_mass_kg=1e-6,
        sphere_radius_m=radius,contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=0.,edge_work_overrides_J_per_m={dry:0.,coated:2e-7},
        interaction_range_m=.0004,time_step_s=1e-6,steps=2,save_every=1)
    native=sim(g,**d)
    checked=sim(g,**d,contact_integration='checked_gauss')
    assert checked.minimum_surface_gap_m[0]==0.
    assert checked.sphere_contact_force_N[0,2]<0.
    assert dict(checked.contact_evaluation_counts).get('native:boundary',0)>=1
    np.testing.assert_allclose(checked.sphere_contact_force_N,native.sphere_contact_force_N,
                               atol=1e-17,rtol=1e-12)


@pytest.mark.parametrize("mode",("reference","checked_gauss"))
def test_optional_cohesive_force_is_separate_readonly_and_does_not_change_default_path(mode):
    g,edges,d=fixture()
    # Hold the sphere outside the repulsive radius but inside the cohesive tail.
    d.update(sphere_center_m=(8e-5,0.,.00108),sphere_velocity_m_per_s=(0.,0.,0.),steps=4)
    field={edges[0]:0.}
    initial=sim(g,**d,contact_integration=mode,edge_work_overrides_J_per_m=field)
    r=sim(g,**d,contact_integration=mode,edge_work_overrides_J_per_m=field,record_cohesive_force=True)
    assert initial.sphere_cohesive_force_N is None
    equal(initial,r)
    assert r.sphere_cohesive_force_N.shape==(5,3)
    assert r.sphere_cohesive_force_N[0,2]<0
    np.testing.assert_allclose(r.sphere_cohesive_force_N,r.sphere_contact_force_N,rtol=1e-10,atol=1e-16)
    with pytest.raises(ValueError):
        r.sphere_cohesive_force_N.setflags(write=True)
    dry=sim(g,**d,edge_work_overrides_J_per_m=dict.fromkeys(edges,0.),record_cohesive_force=True)
    assert np.all(dry.sphere_cohesive_force_N==0.)


def test_cohesive_force_stays_available_on_static_fallback():
    g,edges,d=fixture()
    r=sim(g,**d,edge_work_overrides_J_per_m={edges[0]:1e-13},
        record_cohesive_force=True,contact_integration="checked_gauss")
    assert r.contact_evaluation_counts == (("native:static-domain",33),)
    assert r.sphere_cohesive_force_N[0,2]<0


@pytest.mark.parametrize("mode",("reference","checked_gauss"))
def test_opposing_attractive_forces_cancel_without_erasing_cohesive_energy(mode):
    g=StructureGraph(dimension=3,tolerance=1e-12)
    pairs=[tuple(g.add_node((x,0.,z)) for x in (-.00075,.00075))
           for z in (-.00115,.00115)]
    for pair in pairs:
        g.add_edge(*pair,radius=5e-5)
    nodes=tuple(g.nodes)
    r=sim(g,nodal_masses_kg=dict.fromkeys(nodes,1e-7),fixed_node_ids=nodes,
          axial_EA_N=.001,sphere_center_m=(0.,0.,0.),sphere_velocity_m_per_s=(0.,0.,0.),
          sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=137.,
          work_per_length_J_per_m=2e-7,interaction_range_m=.0004,
          time_step_s=1e-6,steps=2,contact_integration=mode,record_cohesive_force=True)
    assert np.all(r.minimum_surface_gap_m > 0.)
    assert np.all(r.energy_J[:,2] < 0.)
    np.testing.assert_allclose(r.sphere_cohesive_force_N,0.,atol=1e-19,rtol=0.)


@pytest.mark.parametrize("coated_y,velocity,enters", ((.003, 0., False), (.0014, .6, True)))
def test_native_fallback_skips_distant_coating_without_losing_repulsion(coated_y, velocity, enters):
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    edges = []
    for y in (0., coated_y):
        a, b = (graph.add_node((x, y, 0.)) for x in (-.001, .001))
        edges.append(graph.add_edge(a, b, radius=3e-6))
    options = dict(nodal_masses_kg=dict.fromkeys(graph.nodes, 1e-7),
                   fixed_node_ids=tuple(graph.nodes), axial_EA_N=.001,
                   sphere_center_m=(0., .00008, .00082),
                   sphere_velocity_m_per_s=(0., velocity, 0.),
                   sphere_mass_kg=1e-6, sphere_radius_m=.001,
                   contact_kappa_N_per_m2=548., work_per_length_J_per_m=0.,
                   interaction_range_m=.0004, time_step_s=2e-6, steps=200, save_every=10,
                   edge_work_overrides_J_per_m={edges[1]: 2e-7},
                   record_cohesive_force=True)
    native = sim(graph, contact_integration="reference", **options)
    checked = sim(graph, contact_integration="checked_gauss", **options)
    routes = dict(checked.contact_evaluation_counts)
    assert routes["repulsive_outside_coating"] > 0
    assert sum(routes.values()) == options["steps"] + 1
    assert ("native:static-domain" in routes) == enters
    assert bool(np.any(checked.sphere_cohesive_force_N)) == enters
    assert checked.sphere_contact_force_N[0, 2] > 0.
    for field in ("sphere_centers_m", "sphere_velocities_m_per_s", "sphere_contact_force_N",
                  "sphere_cohesive_force_N", "minimum_coated_surface_gap_m", "energy_ledger_J"):
        np.testing.assert_allclose(getattr(checked, field), getattr(native, field),
                                   atol=2e-16, rtol=1e-11)


def test_native_coating_path_remains_available_on_repulsive_refusal(monkeypatch):
    from fibernet.sim.affine_sphere_contact import ContactRefusal
    from fibernet.sim.affine_sphere_contact_numpy import NumpyAffineSphereContact

    graph, edges, options = fixture()
    ends = tuple(graph.add_node((x, .003, 0.)) for x in (-.00075, .00075))
    coating = graph.add_edge(*ends, radius=3e-6)
    options.update(work_per_length_J_per_m=0., sphere_center_m=(0., 0., .0009),
                   steps=4, record_cohesive_force=True)
    options["nodal_masses_kg"].update(dict.fromkeys(ends, 1e-7))
    options["fixed_node_ids"] += ends
    field = {edges[0]: 0., edges[1]: 0., coating: 2e-7}
    reference = sim(graph, **options, edge_work_overrides_J_per_m=field)
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(1)
        raise ContactRefusal("vector repulsive work budget")

    monkeypatch.setattr(NumpyAffineSphereContact, "evaluate_summary_array", refuse)
    checked = sim(graph, **options, edge_work_overrides_J_per_m=field,
                  contact_integration="checked_gauss")
    assert len(attempts) == options["steps"] + 1
    assert checked.contact_evaluation_counts == (("native:static-domain", 5),)
    equal(checked, reference)
    np.testing.assert_array_equal(checked.sphere_cohesive_force_N, 0.)


@pytest.mark.parametrize(
    ("gap", "stiffness", "route"),
    (
        (-3e-5, 3e6, "guarded-gauss"),
        (-2e-10, 3e6, "guarded-gauss"),
        (2e-10, 3e6, "guarded-gauss"),
        (.0004 - 2e-10, 3e6, "guarded-gauss"),
        (-.00048, 3e6, "native:geometry"),
        (-3e-5, np.nextafter(3e6, np.inf), "native:static-domain"),
    ),
)
def test_stiff_coated_contact_preserves_force_and_fallback(gap, stiffness, route):
    g, edges, opts = fixture()
    opts.update(
        sphere_center_m=(.00041, 0., .00105 + gap),
        sphere_velocity_m_per_s=(0., 0., 0.),
        sphere_mass_kg=1e-3,
        contact_kappa_N_per_m2=stiffness,
        time_step_s=1e-9, steps=2, save_every=1,
        edge_work_overrides_J_per_m={edges[0]: 0.},
        record_cohesive_force=True,
    )
    native = sim(g, **opts)
    checked = sim(g, contact_integration="checked_gauss", **opts)
    assert dict(checked.contact_evaluation_counts)[route] >= 1
    assert np.linalg.norm(native.sphere_contact_force_N[0]) > 0
    if gap > .5 * opts["interaction_range_m"]:
        # The general absolute tolerance would let a zero signal pass here.
        # Verify the resolved vertical component independently of near symmetry.
        z = native.sphere_cohesive_force_N[0, 2]
        assert z < 0
        np.testing.assert_allclose(checked.sphere_cohesive_force_N[0, 2], z,
                                   rtol=1e-6, atol=0)
    for name, floor in (
        ("sphere_contact_force_N", 1e-14), ("sphere_cohesive_force_N", 1e-15),
        ("sphere_centers_m", 1e-16), ("energy_ledger_J", 1e-19),
    ):
        actual, reference = getattr(checked, name), getattr(native, name)
        if route.startswith("native:"):
            np.testing.assert_array_equal(actual, reference)
        else:
            np.testing.assert_allclose(actual, reference, rtol=2e-9, atol=floor)
