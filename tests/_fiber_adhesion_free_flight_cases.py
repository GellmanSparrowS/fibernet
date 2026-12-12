import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._guarded_sphere_contact import GuardedContact
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion


def _settings():
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    nodes = [graph.add_node((x, 0., 0.)) for x in (-.002, 0., .002)]
    for a, b in zip(nodes, nodes[1:]):
        graph.add_edge(a, b, radius=.000075)
    return graph, dict(
        nodal_masses_kg=dict.fromkeys(nodes, 1e-6),
        fixed_node_ids=(nodes[0], nodes[-1]),
        axial_EA_N=.001,
        sphere_center_m=(.00027, .00024, .00168),
        sphere_velocity_m_per_s=(.03, .01, -.13),
        sphere_mass_kg=1e-6,
        sphere_radius_m=.001,
        contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=3e-7,
        interaction_range_m=.0004,
        time_step_s=3e-6,
        steps=1250,
        save_every=41,
        contact_integration="checked_gauss",
        record_cohesive_force=True,
    )


def test_certified_stationary_prefix_preserves_native_trace(monkeypatch):
    graph, settings = _settings()
    fast = simulate_fiber_sphere_adhesion(graph, **settings)
    assert dict(fast.contact_evaluation_counts)["certified-free-flight"] > 80
    assert np.any(fast.sphere_contact_force_N)
    monkeypatch.setattr(GuardedContact, "_resting_prefix_steps", lambda *args: 0)
    ref = simulate_fiber_sphere_adhesion(graph, **settings)
    assert fast.node_ids == ref.node_ids
    assert fast.edge_ids == ref.edge_ids
    for key in (
        "saved_steps", "fiber_positions_m", "sphere_centers_m", "sphere_velocities_m_per_s",
        "sphere_contact_force_N", "minimum_surface_gap_m", "energy_ledger_J",
        "sphere_cohesive_force_N",
    ):
        np.testing.assert_array_equal(getattr(fast, key), getattr(ref, key))
    assert sum(dict(fast.contact_evaluation_counts).values()) == settings["steps"] + 1


def test_moving_free_nodes_disable_stationary_prefix(monkeypatch):
    graph, settings = _settings()
    fixed = set(settings["fixed_node_ids"])
    velocities = {node: (0., 0., 0. if node in fixed else 1e-4) for node in graph.nodes}
    settings.update(nodal_velocities_m_per_s=velocities, steps=100)

    def fail(*args):
        raise AssertionError("the stationary-prefix certificate received moving fibers")

    monkeypatch.setattr(GuardedContact, "_resting_prefix_steps", fail)
    result = simulate_fiber_sphere_adhesion(graph, **settings)
    assert "certified-free-flight" not in dict(result.contact_evaluation_counts)
