"""Mixed-work culling is compared directly against bounded scalar contact."""
import math
import numpy as np
from fibernet.examples.fiber_adhesion_web import build_web
from fibernet.sim._edge_adhesion_material import MaterialBroadphaseContact, MaterialContact

def test_native_web_mixed_material_support_preserves_forces():
    g, _, _ = build_web()
    p = {i: tuple(n.position) for i, n in g.nodes.items()}
    L = {i: math.dist(p[e.node_i], p[e.node_j]) for i,e in g.edges.items()}
    field = {i:1.e-7 for i,e in g.edges.items() if p[e.node_i][0] + p[e.node_j][0] > 0.}
    params = dict(sphere_radius=.001, kappa=137., reference_lengths=L, units="SI",
                  work_per_length=0., interaction_range=.0004, edge_work_overrides=field)
    scalar = MaterialContact(g, **params)
    broad = MaterialBroadphaseContact(g, **params)
    for center in ((.0002,.0007,.0013), (.0002,.0007,.00105)):
        s = scalar.evaluate(p, center)
        b = broad.evaluate(p, center)
        assert s.energy.hex() == b.energy.hex()
        assert s.repulsive_energy.hex() == b.repulsive_energy.hex()
        assert s.cohesive_energy.hex() == b.cohesive_energy.hex()
        assert np.asarray(s.sphere_force).tobytes() == np.asarray(b.sphere_force).tobytes()
        assert np.asarray(list(s.node_forces.values())).tobytes() == np.asarray(list(b.node_forces.values())).tobytes()
        stats = broad.last_call_statistics
        assert 0 < stats["proven_zero_edges"] <= len(field)
        assert stats["scalar_logical_sample_charge"] == sum(
            getattr(r, "quadrature_evaluations", 0) for r in s.edge_results.values())


def test_dry_repulsive_boundary_preserves_mixed_contact_and_short_edge_refusal():
    import pytest
    from fibernet import StructureGraph
    from fibernet.sim.affine_sphere_contact import ContactRefusal

    graph = StructureGraph(dimension=3)
    sphere, radius = 2.**-10, 2.**-20
    rho = sphere + radius
    x = 2.**-12
    dry_a, dry_b = [graph.add_node((z, rho, 0.)) for z in (-x, x)]
    wet_a, wet_b = [graph.add_node((z, .00121, .00004)) for z in (-x, x)]
    dry = graph.add_edge(dry_a, dry_b, radius=radius)
    wet = graph.add_edge(wet_a, wet_b, radius=radius)
    params = dict(sphere_radius=sphere, kappa=137.,
                  reference_lengths={dry: 2*x, wet: 2*x}, units="SI",
                  work_per_length=0., interaction_range=.0004,
                  edge_work_overrides={wet: 1.e-7})
    scalar, broad = MaterialContact(graph, **params), MaterialBroadphaseContact(graph, **params)
    points = {i: tuple(n.position) for i, n in graph.nodes.items()}
    for shift in (-2.**-25, 0., 2.**-25):
        center = (0., shift, 0.)
        result = broad.evaluate(points, center)
        reference = scalar.evaluate(points, center)
        assert result == reference
        assert (result.edge_results[dry].repulsive_energy > 0.) == (shift > 0.)
        assert result.edge_results[wet].cohesive_energy < 0.
    malformed = {**points, dry_b: points[dry_a]}
    for model in (scalar, broad):
        with pytest.raises(ContactRefusal, match="shorter-than-1e-12"):
            model.evaluate(malformed, (0., 0., 0.))
