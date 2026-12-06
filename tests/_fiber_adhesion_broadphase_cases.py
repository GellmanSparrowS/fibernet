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
