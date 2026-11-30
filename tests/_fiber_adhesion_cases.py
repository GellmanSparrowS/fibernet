import numpy as np
import pytest

from fibernet.core.structure_graph import StructureGraph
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
