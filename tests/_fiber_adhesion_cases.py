import numpy as np
import pytest

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.affine_sphere_contact_numpy import NumpyAffineSphereContact
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion


def fixture():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    a,b,c=(g.add_node(x) for x in ((-.00075,0.,0.),(.00075,0.,0.),(.00075,.0007,0.)))
    g.add_edge(a,b,radius=.00005)
    g.add_edge(b,c,radius=.00005)
    return g,dict(nodal_masses_kg=dict.fromkeys((a,b,c),1e-7),
                  fixed_node_ids=(a,c),axial_EA_N=.001,
                  sphere_center_m=(0.,0.,.0012),sphere_velocity_m_per_s=(0.,0.,-.05),
                  sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=137.,
                  work_per_length_J_per_m=1e-7,interaction_range_m=.0004,
                  time_step_s=2e-6,steps=41,save_every=10)


def test_attraction_and_inactive_control_on_same_shared_node_graph():
    g,cfg=fixture()
    yes=simulate_fiber_sphere_adhesion(g,**cfg)
    no=simulate_fiber_sphere_adhesion(g,**{**cfg,"work_per_length_J_per_m":0.})
    assert yes.node_ids==tuple(g.nodes) and yes.edge_ids==tuple(g.edges)
    assert np.array_equal(yes.saved_steps,[0,10,20,30,40,41])
    assert yes.fiber_positions_m.shape==(6,3,3)
    assert (yes.fiber_positions_m[:,[0,2]]==yes.fiber_positions_m[0,[0,2]]).all()
    assert yes.sphere_contact_force_N[0,2]<0. and yes.energy_J[0,2]<0.
    assert np.all(no.sphere_contact_force_N==0.)
    assert no.energy_J[0,2]==0.
    assert yes.sphere_centers_m[-1,2]<no.sphere_centers_m[-1,2]
    assert np.ptp(yes.energy_J[:,3])<5e-6*abs(yes.energy_J[0,3])
    with pytest.raises(ValueError):
        yes.sphere_centers_m.setflags(write=True)


@pytest.mark.parametrize("route", ("reference", "checked_gauss"))
@pytest.mark.parametrize("record", (False, True))
def test_dry_step_keeps_contact_forces_in_nodes_insertion_order(route, record):
    nodes = (92, 3, 71)
    xyz = ((-.00075, 0., 0.), (.00075, 0., 0.), (.00075, .0007, 0.))
    graph = StructureGraph.from_dict({
        "dimension": 3, "tolerance": 1e-12,
        "nodes": [{"id": i, "position": x} for i, x in zip(nodes, xyz)],
        "edges": [{"id": 17, "node_i": 92, "node_j": 3, "radius": .00005},
                  {"id": 2, "node_i": 3, "node_j": 71, "radius": .00005}],
    })
    center = (.00015, .00023, .00096)
    provider = NumpyAffineSphereContact(
        graph, sphere_radius=.001, kappa=137., units="SI",
        reference_lengths={17: .0015, 2: .0007},
    )
    expected = provider.evaluate(dict(zip(nodes, xyz)), center)
    dt, mass = 2e-6, 1e-7
    result = simulate_fiber_sphere_adhesion(
        graph, nodal_masses_kg=dict.fromkeys(nodes, mass), fixed_node_ids=(92, 71),
        axial_EA_N=.001, sphere_center_m=center, sphere_velocity_m_per_s=(0., 0., 0.),
        sphere_mass_kg=1e-6, sphere_radius_m=.001, contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=0., interaction_range_m=.0004,
        time_step_s=dt, steps=1, save_every=1, contact_integration=route,
        record_cohesive_force=record,
    )
    assert result.node_ids == nodes
    assert result.edge_ids == (17, 2)
    assert expected.sphere_force[2] > 0.
    assert expected.node_forces[3][2] < 0.
    assert np.array_equal(result.sphere_contact_force_N[0], expected.sphere_force)
    np.testing.assert_allclose(
        result.fiber_positions_m[1, 1], xyz[1] + .5*dt**2*np.asarray(expected.node_forces[3])/mass,
        rtol=0., atol=5e-19,
    )
    assert np.array_equal(result.fiber_positions_m[1, (0, 2)], result.fiber_positions_m[0, (0, 2)])
    if record:
        assert np.array_equal(result.sphere_cohesive_force_N, np.zeros((2, 3)))
    else:
        assert result.sphere_cohesive_force_N is None

@pytest.mark.parametrize("overrides",[
    {"time_step_s":1e-3},{"steps":False},{"fixed_node_ids":(0,0)},
    {"fixed_node_ids":(7,)},{"nodal_masses_kg":{0:1e-7}},
    {"sphere_mass_kg":0.},{"work_per_length_J_per_m":-1e-7},
    {"interaction_range_m":float("nan")},
])
def test_invalid_request_fails_before_motion(overrides):
    g,cfg=fixture()
    with pytest.raises(ValueError):
        simulate_fiber_sphere_adhesion(g,**{**cfg,**overrides})


def test_public_orb_web_has_one_shared_continuous_spiral():
    from fibernet.examples.fiber_adhesion_web import build_web

    graph,anchors,mass=build_web()
    assert (graph.num_nodes,graph.num_edges,len(anchors))==(897,992,16)
    assert all(m>0. for m in mass.values()) and set(mass)==set(graph.nodes)
    radial_nodes=set()
    spiral=[]
    for e in graph.edges.values():
        if e.radius==.000075:
            radial_nodes.update((e.node_i,e.node_j))
        else:
            assert e.radius==.00005
            spiral.append((e.node_i,e.node_j))
    assert len(spiral)==524
    assert all(a[1]==b[0] for a,b in zip(spiral[:-1],spiral[1:]))
    assert len(radial_nodes & {k for edge in spiral for k in edge})==97


@pytest.mark.parametrize("route", ("reference", "checked_gauss"))
@pytest.mark.parametrize("height, region", ((.00094, "compression"), (.00118, "adhesion"),
                                             (.0016, "outside")))
def test_fixed_fiber_contact_is_invariant_to_collinear_edge_split(route, height, region):
    # This controls contact integration only. Free subdivision nodes would
    # change the dynamics and are intentionally not part of this comparison.
    first = 2**54
    a, b, branch, mid = (first + i for i in (0, 3, 7, 11))
    p = (-.00072, 0., 0.)
    q = (.00064, 0., 0.)
    nodes = [
        {"id": a, "position": p},
        {"id": b, "position": q},
        {"id": branch, "position": (.0009, .00062, .00012)},
    ]
    split = {"id": mid, "position": (.63*p[0] + .37*q[0], 0., 0.)}
    edge = {"id": first + 21, "node_i": a, "node_j": b, "radius": .00005}
    side = {"id": first + 42, "node_i": b, "node_j": branch, "radius": .000075}

    def run(subdivide):
        pieces = [dict(edge, node_j=mid), dict(edge, id=first+55, node_i=mid)]
        graph = StructureGraph.from_dict({
            "dimension": 3,
            "tolerance": 1e-12,
            "nodes": nodes + [split] if subdivide else nodes,
            "edges": [side] + (pieces if subdivide else [edge]),
        })
        return simulate_fiber_sphere_adhesion(
            graph, nodal_masses_kg=dict.fromkeys(graph.nodes, 1e-7),
            fixed_node_ids=tuple(graph.nodes), axial_EA_N=.001,
            sphere_center_m=(.00011, .00015, height), sphere_velocity_m_per_s=(0., 0., 0.),
            sphere_mass_kg=1e-6, sphere_radius_m=.001, contact_kappa_N_per_m2=137.,
            work_per_length_J_per_m=1e-7, interaction_range_m=.0004,
            time_step_s=1e-8, steps=1, save_every=1, contact_integration=route,
            record_cohesive_force=True,
        )

    whole, split_result = run(False), run(True)
    for name, atol in (("sphere_contact_force_N", 4e-17), ("sphere_cohesive_force_N", 4e-17),
                       ("minimum_surface_gap_m", 2e-15)):
        np.testing.assert_allclose(getattr(whole, name)[0], getattr(split_result, name)[0],
                                   rtol=2e-9, atol=atol)
    np.testing.assert_allclose(whole.energy_J[0, 2], split_result.energy_J[0, 2],
                               rtol=2e-9, atol=2e-21)
    gap = whole.minimum_surface_gap_m[0]
    total_z = whole.sphere_contact_force_N[0, 2]
    cohesive_z = whole.sphere_cohesive_force_N[0, 2]
    if region == "compression":
        assert gap < 0 and total_z > 0 > cohesive_z
    elif region == "adhesion":
        assert 0 < gap < .0004 and total_z < 0
        assert total_z == pytest.approx(cohesive_z, abs=4e-17, rel=2e-9)
    else:
        assert gap > .0004 and total_z == cohesive_z == whole.energy_J[0, 2] == 0



def test_stiff_contact_cannot_return_numerically_created_energy():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    a=g.add_node((-.00075,0.,0.))
    b=g.add_node((.00075,0.,0.))
    g.add_edge(a,b,radius=.00005)
    with pytest.raises(ValueError,match="energy drift.*reduce time_step"):
        simulate_fiber_sphere_adhesion(g,nodal_masses_kg={a:1.,b:1.},
            fixed_node_ids=(a,b),axial_EA_N=.001,sphere_center_m=(0.,0.,.001),
            sphere_velocity_m_per_s=(0.,0.,0.),sphere_mass_kg=1e-6,sphere_radius_m=.001,
            contact_kappa_N_per_m2=1e6,work_per_length_J_per_m=0.,interaction_range_m=.0004,
            time_step_s=.00008,steps=4)


def test_cli_only_publishes_after_both_cases_pass(monkeypatch,tmp_path):
    from fibernet.examples import fiber_adhesion_web as demo
    g,cfg=fixture()
    a=simulate_fiber_sphere_adhesion(g,**cfg)

    def fail_second(*args,**kwargs):
        if kwargs["work_per_length_J_per_m"]:
            raise ValueError("second run refused")
        return a

    monkeypatch.setattr(demo,"simulate_fiber_sphere_adhesion",fail_second)
    directory=tmp_path/"web"
    with pytest.raises(ValueError,match="second run refused"):
        demo.run(directory,until=.006)
    assert not directory.exists()
    assert list(tmp_path.iterdir())==[]


def test_resolved_timestep_rejects_complete_contact_tunneling():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    a=g.add_node((-.00075,0.,0.))
    b=g.add_node((.00075,0.,0.))
    g.add_edge(a,b,radius=.00005)
    with pytest.raises(ValueError,match="relative contact movement.*reduce time_step"):
        simulate_fiber_sphere_adhesion(g,nodal_masses_kg={a:1.,b:1.},
            fixed_node_ids=(a,b),axial_EA_N=.001,sphere_center_m=(0.,0.,.0005),
            sphere_velocity_m_per_s=(0.,0.,-1.),sphere_mass_kg=1e-6,sphere_radius_m=.0001,
            contact_kappa_N_per_m2=1e6,work_per_length_J_per_m=0.,interaction_range_m=.0004,
            time_step_s=.001,steps=1)


def test_nonstandard_arithmetic_refuses_without_mutating_runtime(monkeypatch):
    from fibernet.sim import fiber_adhesion as module

    g, cfg = fixture()
    def unavailable():
        raise module._SubnormalRoundoffError("subnormal roundoff arithmetic is unavailable")

    monkeypatch.setattr(module, "_require_gradual_underflow", unavailable)
    for w in (0., cfg["work_per_length_J_per_m"]):
        with pytest.raises(ValueError, match="gradual binary64 underflow.*fresh Python process"):
            module.simulate_fiber_sphere_adhesion(g, **{**cfg, "work_per_length_J_per_m": w})


def test_passive_fiber_loss_matches_analytic_controls():
    import math

    g=StructureGraph(dimension=3,tolerance=1e-12)
    a,b=[g.add_node(p) for p in ((0.,0.,0.),(.01,0.,0.))]
    g.add_edge(a,b,radius=.00008)
    m=2e-6;L=.01;ea=.002;drag=100.;dt=2e-6;steps=1500;t=np.arange(steps+1)*dt
    base=dict(graph=g,nodal_masses_kg={a:m,b:m},fixed_node_ids=(),axial_EA_N=ea,
      sphere_center_m=(0,0,.050),sphere_velocity_m_per_s=(.03,0,0),sphere_mass_kg=3e-6,
      sphere_radius_m=.001,contact_kappa_N_per_m2=137.,work_per_length_J_per_m=0.,
      interaction_range_m=.0004,time_step_s=dt,steps=steps,save_every=1)
    r=simulate_fiber_sphere_adhesion(**base,fiber_drag_rate_per_s=drag,nodal_velocities_m_per_s={a:(.02,0,0),b:(.02,0,0)})
    np.testing.assert_array_equal(r.energy_ledger_J,
                                  [math.fsum((h, *loss)) for h, loss in
                                   zip(r.energy_J[:, 3], r.fiber_dissipation_J)])
    K0=.5*(2*m)*.02**2
    np.testing.assert_allclose(r.fiber_dissipation_J[:,0],K0*(1-np.exp(-2*drag*t)),atol=5e-22,rtol=1e-11)
    assert not np.any(r.fiber_dissipation_J[:,1])
    assert set(r.sphere_velocities_m_per_s[:,0])=={.03}
    np.testing.assert_allclose(r.sphere_centers_m[:,0],.03*t,atol=1e-18,rtol=1e-12)
    print('ambient drag analytic, free sphere velocity untouched')

    for eta in (0.,2e-8,1e-7):
        sn=simulate_fiber_sphere_adhesion(**base,fiber_axial_eta_A_N_s=eta,
            nodal_velocities_m_per_s={a:(-.01,0,0),b:(.01,0,0)})
        damping=eta/(m*L)
        omega=math.sqrt(2*ea/(m*L)-damping*damping)
        e=sn.fiber_positions_m[:,1,0]-sn.fiber_positions_m[:,0,0]-L
        ref=.02*np.exp(-damping*t)*np.sin(omega*t)/omega
        np.testing.assert_allclose(e,ref,atol=2e-12,rtol=8e-8)
        assert not np.any(sn.fiber_dissipation_J[:,0])
        assert np.all(np.diff(sn.fiber_dissipation_J[:,1])>=0)
        np.testing.assert_allclose(sn.energy_J[:,3]+sn.fiber_dissipation_J.sum(axis=1),sn.energy_J[0,3],rtol=4e-8)
        assert set(sn.sphere_velocities_m_per_s[:,0])=={.03}
        print("axial ηA",eta,"dissipation",sn.fiber_dissipation_J[-1,1],"max displacement error",max(abs(e-ref)))

    assert not sn.fiber_dissipation_J.flags.writeable
    for name,v in (('fiber_axial_eta_A_N_s',-1.),('fiber_drag_rate_per_s',float('inf')),
                   ('fiber_axial_eta_A_N_s',1.),('fiber_drag_rate_per_s',1e6)):
        try: simulate_fiber_sphere_adhesion(**base,**{name:v})
        except ValueError as err: assert 'fiber' in str(err)
        else: raise AssertionError((name,v))


def test_shared_node_viscous_split_converges_to_independent_matrix_flow():
    from fibernet.sim._fiber_dissipation import FiberDissipation

    first, second = np.array([0, 1]), np.array([1, 2])
    lengths = np.array([.01, .016])
    positions = np.array([[0., 0., 0.], [.01, 0., 0.], [.026, 0., 0.], [.05, 0., .03]])
    masses = np.array([2e-6, 3e-6, 5e-6, 4e-6])
    initial = np.array([[.03, .02, 0.], [-.01, .04, 0.], [.02, .06, 0.], [.08, 0., 0.]])
    eta_A = 1e-4
    duration = .002
    # Build the unsplit reference by diagonalizing the symmetric drag matrix
    # in mass-weighted coordinates. No assumptions about endpoint coloring.
    G = np.array([[-1., 1., 0.], [0., -1., 1.]])
    root = np.sqrt(masses[:-1])
    D = (G.T @ np.diag(eta_A / lengths) @ G) / (root[:, None] * root[None, :])
    lam, V = np.linalg.eigh(D)
    want = (V @ (np.exp(-lam*duration) * (V.T @ (root * initial[:-1, 0])))) / root
    errors = []
    for count in (32, 64, 128):
        old = initial.copy()
        effects = FiberDissipation(first, second, lengths, masses, np.array([], dtype=int),
                                   duration/count, 0., eta_A)
        for _ in range(count):
            effects.apply(positions, old)
            effects.apply(positions, old, reverse=True)
        np.testing.assert_array_equal(old[:, 1:], initial[:, 1:])
        np.testing.assert_array_equal(old[-1], initial[-1])
        assert np.dot(masses[:-1], old[:-1, 0]) == pytest.approx(
            np.dot(masses[:-1], initial[:-1, 0]), abs=1e-21, rel=1e-13)
        net_loss = .5 * np.sum(masses[:, None] * (initial**2 - old**2))
        assert effects.axial_work == pytest.approx(net_loss, abs=1e-21, rel=1e-12)
        errors.append(np.linalg.norm(old[:-1, 0]-want))
    assert 3.9 < errors[0] / errors[1] < 4.1
    assert 3.9 < errors[1] / errors[2] < 4.1


def _checked_fixture(**overrides):
    graph, config = fixture()
    config.update(overrides)
    return graph, config


def _checked_outputs(r):
    return (r.saved_steps,r.fiber_positions_m,r.sphere_centers_m,r.sphere_velocities_m_per_s,
            r.sphere_contact_force_N,r.minimum_surface_gap_m,r.energy_J,r.fiber_dissipation_J)

def test_positive_checked_trajectory_matches_reference_and_reports_path():
    g,cfg=_checked_fixture()
    a=simulate_fiber_sphere_adhesion(g,**cfg)
    b=simulate_fiber_sphere_adhesion(g,**cfg,contact_integration='checked_gauss')
    assert a.contact_evaluation_counts==(('reference',42),)
    assert dict(b.contact_evaluation_counts)['guarded-gauss']>0
    assert sum(n for route,n in b.contact_evaluation_counts)==42
    for r,s in zip(_checked_outputs(a),_checked_outputs(b)):
        np.testing.assert_allclose(r,s,rtol=5e-10,atol=1e-17)

@pytest.mark.parametrize('settings,route',[
    ({'work_per_length_J_per_m':0.},'reference'),
    ({'sphere_radius_m':.00015},'native:static-domain'),
])
def test_inactive_or_outside_domain_returns_exact_native(settings,route):
    g,cfg=_checked_fixture(**settings)
    a=simulate_fiber_sphere_adhesion(g,**cfg)
    b=simulate_fiber_sphere_adhesion(g,**cfg,contact_integration='checked_gauss')
    assert b.contact_evaluation_counts==((route,42),)
    for r,s in zip(_checked_outputs(a),_checked_outputs(b)):
        np.testing.assert_array_equal(r,s)

def test_unknown_backend_is_rejected():
    g,cfg=_checked_fixture()
    for argument in ('',None,1,'fast'):
        with pytest.raises(ValueError,match='contact_integration'):
            simulate_fiber_sphere_adhesion(g,**cfg,contact_integration=argument)


def test_checked_to_reference_switch_preserves_native_motion():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    a,b=(g.add_node(x) for x in ((-.001,0.,0.),(.001,0.,0.)))
    g.add_edge(a,b,radius=.00005)
    kw=dict(nodal_masses_kg={a:1e-7,b:1e-7},fixed_node_ids=(a,b),axial_EA_N=.001,
        sphere_center_m=(0.,0.,.00109),sphere_velocity_m_per_s=(0.,0.,-.15),sphere_mass_kg=1e-6,
        sphere_radius_m=.001,contact_kappa_N_per_m2=5.,work_per_length_J_per_m=1e-8,
        interaction_range_m=.0004,time_step_s=3e-6,steps=1200,save_every=40)
    ref=simulate_fiber_sphere_adhesion(g,**kw)
    fast=simulate_fiber_sphere_adhesion(g,**kw,contact_integration='checked_gauss')
    routes=dict(fast.contact_evaluation_counts)
    assert routes['guarded-gauss']>0 and routes['native:geometry']>0 and sum(routes.values())==1201
    np.testing.assert_allclose(fast.sphere_centers_m,ref.sphere_centers_m,atol=1e-15,rtol=2e-10)
    np.testing.assert_allclose(fast.sphere_contact_force_N,ref.sphere_contact_force_N,atol=1e-12,rtol=2e-8)
    np.testing.assert_allclose(fast.energy_J,ref.energy_J,atol=1e-19,rtol=2e-8)


@pytest.mark.parametrize("defect", ("masked-local-error", "floating-point-error"))
def test_unresolved_checked_evaluation_reuses_reference(monkeypatch, defect):
    from fibernet.sim._guarded_sphere_contact import _BatchContact

    raw = _BatchContact.evaluate

    def corrupted(self, xyz, center, intact):
        if len(self.xi) == 12:
            return raw(self, xyz, center, intact)
        if defect == "floating-point-error":
            raise FloatingPointError("deliberate arithmetic refusal")
        energy, sphere, nodes, edges = raw(self, xyz, center, intact)
        # Equal and opposite endpoint errors, invisible to aggregate totals.
        edges[1][0, 0] += 1e-11
        edges[2][0, 0] -= 1e-11
        return energy, sphere, nodes, edges

    monkeypatch.setattr(_BatchContact, "evaluate", corrupted)
    g, cfg = _checked_fixture(steps=3)
    reference = simulate_fiber_sphere_adhesion(g, **cfg)
    checked = simulate_fiber_sphere_adhesion(g, contact_integration="checked_gauss", **cfg)
    assert checked.contact_evaluation_counts == (("native:quadrature", 4),)
    for native, candidate in zip(_checked_outputs(reference), _checked_outputs(checked)):
        np.testing.assert_array_equal(native, candidate)


@pytest.mark.parametrize("provider", ("_backend", "_zero_candidates"))
def test_optional_screening_refusal_falls_through_to_reference(monkeypatch, provider):
    from fibernet.sim import _guarded_sphere_contact as guard

    def refused(*args):
        if provider == "_backend":
            raise ImportError("optional interval backend")
        raise ArithmeticError("optional outward screening")

    monkeypatch.setattr(guard, provider, refused)
    g, cfg = _checked_fixture(steps=3)
    native = simulate_fiber_sphere_adhesion(g, **cfg)
    checked = simulate_fiber_sphere_adhesion(g, contact_integration="checked_gauss", **cfg)
    assert checked.contact_evaluation_counts == (("native:arithmetic", 4),)
    for a, b in zip(_checked_outputs(native), _checked_outputs(checked)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("side", (-1, 1))
def test_cohesive_support_boundary_near_endpoint_is_not_guessed(side):
    import math

    g = StructureGraph(dimension=3, tolerance=1e-12)
    a, b = (g.add_node(x) for x in ((-.00075, 0., 0.), (.00075, 0., 0.)))
    g.add_edge(a, b, radius=.00005)
    x = .000751  # Closest point is the segment endpoint, not its infinite line.
    z = math.sqrt((.00145 + side*1e-17)**2 - (x - .00075)**2)
    cfg = dict(nodal_masses_kg={a: 1e-7, b: 1e-7}, fixed_node_ids=(a, b),
        axial_EA_N=.001, sphere_center_m=(x, 0., z),
        sphere_velocity_m_per_s=(0., 0., 0.), sphere_mass_kg=1e-6,
        sphere_radius_m=.001, contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=1e-7, interaction_range_m=.0004,
        time_step_s=2e-6, steps=1, save_every=1)
    reference = simulate_fiber_sphere_adhesion(g, **cfg)
    checked = simulate_fiber_sphere_adhesion(g, contact_integration="checked_gauss", **cfg)
    assert checked.contact_evaluation_counts == (("native:boundary", 2),)
    for a, b in zip(_checked_outputs(reference), _checked_outputs(checked)):
        np.testing.assert_array_equal(a, b)
    if side < 0:
        assert checked.sphere_contact_force_N[0, 2] < 0
    else:
        assert not checked.sphere_contact_force_N.any()


def _tiled_fixture(n):
    g=StructureGraph(dimension=3,tolerance=1e-12)
    a,b=(g.add_node(q) for q in ((-.00075,0.,0.),(.00075,0.,0.)))
    for _ in range(n):
        g.add_edge(a,b,radius=5e-5,allow_parallel=True)
    common=dict(nodal_masses_kg=dict.fromkeys((a,b),1e-7),fixed_node_ids=(a,b),axial_EA_N=.001,
        sphere_center_m=(0.,0.,.0012),sphere_velocity_m_per_s=(0.,0.,-.025),
        sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=1e-7,interaction_range_m=.0004,
        time_step_s=2e-6,steps=3,save_every=1)
    return g,common


def _measure_tiled(g, common):
    exact=simulate_fiber_sphere_adhesion(g,**common)
    tiled=simulate_fiber_sphere_adhesion(g,contact_integration="checked_gauss",**common)
    return exact,tiled


@pytest.mark.parametrize("budget,route",((70,"guarded-gauss-tiled"),(257,"native:active-budget")))
def test_contact_tile_budget_and_reference_match(budget,route):
    g,common=_tiled_fixture(budget)
    exact,tiled=_measure_tiled(g,common)
    assert tiled.contact_evaluation_counts==((route,4),)
    np.testing.assert_allclose(exact.sphere_centers_m,tiled.sphere_centers_m,rtol=0,atol=1e-16)
    np.testing.assert_allclose(exact.sphere_contact_force_N,tiled.sphere_contact_force_N,rtol=1e-11,atol=1e-16)
    np.testing.assert_allclose(exact.energy_J,tiled.energy_J,rtol=1e-11,atol=1e-19)


def test_unresolved_last_tile_abandons_full_frame(monkeypatch):
    from fibernet.sim._guarded_sphere_contact import _BatchContact
    g,common=_tiled_fixture(70)
    raw=_BatchContact.evaluate
    def bad(self,xyz,c,mask):
        e,f,n,x=raw(self,xyz,c,mask)
        if len(self.xi)==20 and np.count_nonzero(mask)==6:
            x[1][0,0]+=1e-9
            x[2][0,0]-=1e-9
        return e,f,n,x
    monkeypatch.setattr(_BatchContact,"evaluate",bad)
    exact,tiled=_measure_tiled(g,common)
    assert tiled.contact_evaluation_counts==(("native:quadrature",4),)
    np.testing.assert_array_equal(exact.sphere_centers_m,tiled.sphere_centers_m)
    np.testing.assert_array_equal(exact.sphere_contact_force_N,tiled.sphere_contact_force_N)
    np.testing.assert_array_equal(exact.energy_J,tiled.energy_J)


def test_web_coating_material_budget_and_continuous_spiral():
    from fibernet.examples import fiber_adhesion_web as demo

    graph, _, _ = demo.build_web()
    cases, comparison = demo._coating_cases(graph, True)
    assert tuple(key for key, _, _ in cases) == ("uniform", "spiral_only")
    _, uniform, uniform_overrides = cases[0]
    _, default_spiral_work, spiral = cases[1]
    assert uniform > 0 and uniform_overrides is None and default_spiral_work == 0
    assert set(spiral) == {i for i, edge in graph.edges.items() if edge.radius == .00005}
    assert 0 < len(spiral) < graph.num_edges
    ordered = [graph.edges[i] for i in spiral]
    assert all(a.node_j == b.node_i for a, b in zip(ordered[:-1], ordered[1:]))

    lengths = {i: np.linalg.norm(graph.nodes[e.node_j].position -
                                  graph.nodes[e.node_i].position)
               for i, e in graph.edges.items()}
    assert comparison["nominal_work_J"] == pytest.approx(
        sum(spiral[i] * lengths[i] for i in spiral), rel=1e-13)
    assert comparison["nominal_work_J"] == pytest.approx(
        uniform * sum(lengths.values()), rel=1e-13)


@pytest.mark.parametrize("compare,names", [
    (False, ("without_adhesion", "with_adhesion")),
    (True, ("uniform", "spiral_only")),
])
def test_web_coating_cli_output_contract(monkeypatch, tmp_path, compare, names):
    import json
    import sys

    from fibernet.examples import fiber_adhesion_web as demo

    graph, settings = fixture()
    result = simulate_fiber_sphere_adhesion(graph, **settings)
    calls = []

    def simulate(web, *, work_per_length_J_per_m, edge_work_overrides_J_per_m, **other):
        calls.append((web, work_per_length_J_per_m, edge_work_overrides_J_per_m, other))
        return result

    monkeypatch.setattr(demo, "simulate_fiber_sphere_adhesion", simulate)
    directory = tmp_path / "web"
    argv = ["fiber_adhesion_web", "--output", str(directory), "--until", "0.006"]
    if compare:
        argv.append("--compare-coatings")
    monkeypatch.setattr(sys, "argv", argv)
    demo.main()

    assert {p.name for p in directory.iterdir()} == {*(f"{name}.npz" for name in names),
                                                    "summary.json"}
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"model", "nodes", "edges", "time_step_s", "duration_s", *names,
                            *({"coating"} if compare else set())}
    first, second = calls
    assert first[0] is second[0] and first[3] == second[3]
    assert first[2] is None
    if compare:
        assert first[1] == 1e-7 and second[1] == 0
        assert set(second[2]) == set(first[0].metadata["spiral_edge_ids"])
        assert set(second[2].values()) == {summary["coating"]["spiral_work_per_length_J_per_m"]}
    else:
        assert (first[1], second[1], second[2]) == (0., 1e-7, None)
    for name in names:
        with np.load(directory / f"{name}.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["sphere_centers_m"], result.sphere_centers_m)

def test_conservation_ledger_keeps_group_order_and_original_fields():
    from dataclasses import asdict, replace
    import math

    g, cfg = fixture()
    result = simulate_fiber_sphere_adhesion(g, **cfg)
    np.testing.assert_array_equal(result.energy_ledger_J, result.energy_J[:, 3])
    assert 'energy_ledger_J' not in asdict(result)
    assert result.energy_ledger_J.ndim == 1
    with pytest.raises(ValueError):
        result.energy_ledger_J.setflags(write=True)

    # An exact halfway increment rounds down at each stage. Flattening all
    # terms into a single fsum gives a different answer.
    half_ulp = 2.0**-53
    energy = np.zeros((2, 4))
    energy[:, 3] = [1., -.25]
    loss = np.array([[half_ulp, 0.], [.07, .03]])
    point = np.array([[half_ulp, 0.], [.11, .03]])
    strand = np.array([[half_ulp, 0.], [.05, .04]])
    combined = replace(result, energy_J=energy, fiber_dissipation_J=loss,
                       junction_energy_J=point, body_seam_energy_J=strand)
    expected = [math.fsum((math.fsum((math.fsum((total, *first)), *second)), *third))
                for total, first, second, third in zip(energy[:, 3], loss, point, strand)]
    np.testing.assert_array_equal(combined.energy_ledger_J, expected)
    assert combined.energy_ledger_J[0] != math.fsum((1., half_ulp, half_ulp, half_ulp))


def test_web_anchor_cli_keeps_topology_and_separates_controls(monkeypatch, tmp_path):
    from dataclasses import replace
    import json
    import sys

    from fibernet.examples import fiber_adhesion_web as demo

    graph, settings = fixture()
    sample = simulate_fiber_sphere_adhesion(graph, **settings)
    calls = []

    def simulate(web, **kw):
        calls.append((web, kw))
        ids = tuple(web.nodes)
        points = np.array([web.nodes[i].position for i in ids])
        positions = np.repeat(points[None, ...], 2, axis=0)
        original_rim = tuple(i for i in ids if
                             np.linalg.norm(web.nodes[i].position[:2]) == pytest.approx(.02))
        if len(kw["fixed_node_ids"]) == 16:
            positions[1, [ids.index(i) for i in original_rim], 2] -= 1e-3
        return replace(sample, node_ids=ids, fiber_positions_m=positions,
                       sphere_cohesive_force_N=np.zeros_like(sample.sphere_contact_force_N))

    monkeypatch.setattr(demo, "simulate_fiber_sphere_adhesion", simulate)
    out = tmp_path / "anchors"
    argv = ["fiber_adhesion_web", "--output", str(out), "--until", "0.006"]
    monkeypatch.setattr(sys, "argv", [*argv, "--compare-anchors", "--compare-coatings"])
    with pytest.raises(SystemExit) as exc:
        demo.main()
    assert exc.value.code == 2 and not out.exists() and not calls
    monkeypatch.setattr(sys, "argv", [*argv, "--compare-anchors"])
    demo.main()

    names = ("fixed_rim_dry", "fixed_rim_coated", "compliant_rim_dry", "compliant_rim_coated")
    assert {p.name for p in out.iterdir()} == {"summary.json", *(f"{name}.npz" for name in names)}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (summary["nodes"], summary["edges"]) == (913, 1008)
    control = summary["anchor_support"]
    distal, rim = tuple(control["distal_node_ids"]), tuple(control["rim_node_ids"])
    assert len(distal) == len(rim) == 16 and set(distal).isdisjoint(rim)
    assert len(calls) == 4 and all(web is calls[0][0] for web, _ in calls)
    for i, (name, (web, kwargs)) in enumerate(zip(names, calls)):
        fixed = distal + rim if i < 2 else distal
        assert kwargs["fixed_node_ids"] == fixed
        assert kwargs["nodal_masses_kg"] is calls[0][1]["nodal_masses_kg"]
        assert kwargs["edge_work_overrides_J_per_m"] == dict.fromkeys(
            control["nonadhesive_tail_edge_ids"], 0.)
        assert kwargs["work_per_length_J_per_m"] == (4e-7 if i % 2 else 0.)
        assert kwargs["sphere_velocity_m_per_s"] == (0., 0., -.25)
        assert summary[name]["maximum_sampled_rim_vertical_motion_m"] == (0. if i < 2 else .001)
        with np.load(out / f"{name}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["fixed_node_ids"], fixed)
            assert data["sphere_cohesive_force_N"].shape == sample.sphere_contact_force_N.shape


@pytest.mark.parametrize(("gap_um", "expected"), (
    ([-1., .6, .7, .8, .05, .02], [False]),
    ([-1., .6, .7, .8, .05, 0., -.02], [True]),
    ([-1., .6, .7, .8, .05, .6, .7, .8, -.02], [False, True]),
    ([-1., .6, .7, .8], [False]),
))
def test_web_reports_compression_not_merely_a_smaller_positive_gap(gap_um, expected):
    from types import SimpleNamespace

    from fibernet.examples.fiber_adhesion_web import summarize

    gap = np.asarray(gap_um) * 1e-6
    result = SimpleNamespace(minimum_surface_gap_m=gap, energy_J=np.zeros((len(gap), 4)),
                             energy_ledger_J=np.zeros(len(gap)),
                             sphere_velocities_m_per_s=np.zeros((len(gap), 3)))
    report = summarize(result, 2e-6)
    assert [interval["recontact"] for interval in report["above_gap_intervals"]] == expected
    assert report["first_compression_s"] == 0.
