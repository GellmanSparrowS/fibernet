"""Default refusal and scientific alternatives to known legacy lattice motifs."""
import numpy as np
import pytest
import fibernet as fn
from fibernet.gen import ordered, metamaterials, variants, unified


@pytest.mark.parametrize("family,generate,options", [
    ("kagome", fn.pattern_2d, dict(unit="kagome", grid=2)),
    ("kagome", unified.lattice_2d, dict(topology="kagome", grid_size=(2,2))),
    ("kagome", ordered.kagome_lattice_2d, dict(grid_size=(2,2))),
    ("kagome", metamaterials.kagome_lattice_2d, dict(grid_size=(2,2))),
    ("octet", fn.pattern_3d, dict(unit="octet", grid=1)),
    ("octet", ordered.octet_truss_3d, dict(grid_size=(1,1,1))),
    ("octet", metamaterials.proper_octet_truss_3d, dict(grid_size=(1,1,1))),
    ("octet", unified.lattice_3d, dict(topology="octet", grid_size=(1,1,1))),
    ("diamond", unified.lattice_3d, dict(topology="diamond", grid_size=(2,2,2))),
    ("diamond_3d", fn.pattern_3d, dict(unit="diamond_3d", grid=1)),
    ("bcc", fn.pattern_3d, dict(unit="bcc", grid=1)),
    ("fcc", fn.pattern_3d, dict(unit="fcc", box=(1,2,3), grid=1)),
])
def test_invalid_standard_names_require_explicit_tagged_historical_optin(family, generate, options):
    with pytest.raises(ValueError, match="unverified historical geometry"):
        generate(**options)
    with pytest.raises(ValueError, match="unverified historical geometry"):
        generate(**options, legacy_geometry=1)
    result = generate(**options, legacy_geometry=True)
    assert result.metadata["legacy_geometry"] is True
    assert result.metadata["requested_family"] == family
    assert result.metadata["physical_family"] == "unverified_historical_geometry"


@pytest.mark.parametrize("name,options", [
    ("lattice_2d", dict(topology="kagome", grid_size=(2,2))),
    ("lattice_3d", dict(topology="octet", grid_size=(1,1,1))),
    ("lattice_3d", dict(topology="diamond", grid_size=(2,2,2))),
])
def test_factory_dispatch_refuses_default_invalid_topology(name, options):
    from fibernet import api
    with pytest.raises(ValueError, match="unverified historical geometry"):
        api.create(name, **options)


def _graph_labels(graph, a):
    import networkx as nx
    labels = {nid: tuple(np.rint(2 * node.position/a).astype(int)) for nid, node in graph.nodes.items()}
    for nid, label in labels.items():
        np.testing.assert_allclose(graph.nodes[nid].position/a, np.asarray(label)/2, atol=1e-12)
    pairs = {tuple(sorted((labels[e.node_i], labels[e.node_j]))) for e in graph.edges.values()}
    assert len(pairs) == graph.num_edges
    g = nx.Graph()
    g.add_nodes_from(labels.values())
    g.add_edges_from(pairs)
    assert nx.is_connected(g)
    assert max(dict(g.degree()).values()) == 12
    assert all(sorted(abs(x-y) for x,y in zip(u,v)) == [0,1,1] for u,v in pairs)
    return set(labels.values()), pairs


def test_canonical_octet_and_safe_cubic_fcc_share_nearest_neighbor_geometry():
    baseline = None
    for a in (1., .001, 1e-6, 1000.):
        g = fn.octet_fcc_v1(a=a, grid=(2,2,2), radius=.01*a, material=fn.Material())
        assert (g.num_nodes, g.num_edges) == (63,240)
        labels = _graph_labels(g, a)
        if baseline is None:
            baseline = labels
        else:
            assert labels == baseline
        if a <= 2e-6:
            with pytest.raises(ValueError, match="merging tolerance"):
                fn.pattern_3d(unit="fcc", grid=(2,2,2), box=(a,)*3, radius=.01*a)
        else:
            fcc = fn.pattern_3d(unit="fcc", grid=(2,2,2), box=(a,)*3, radius=.01*a)
            assert _graph_labels(fcc, a) == baseline


def test_canonical_diamond_retains_quarter_lattice_four_coordination():
    import networkx as nx
    def labels(net, a):
        G = nx.Graph()
        for fiber in net.fibers:
            np.testing.assert_allclose(fiber.length/a, np.sqrt(3)/4, rtol=1e-12)
            u, v = (tuple(np.rint(4*p/a).astype(int)) for p in (fiber.start_point, fiber.end_point))
            G.add_edge(u,v)
        assert len(G) == 64 and G.number_of_edges() == 86
        assert max(dict(G.degree()).values()) == 4 and nx.is_connected(G)
        return {tuple(sorted(e)) for e in G.edges}
    baseline = None
    for generate in (metamaterials.diamond_lattice_3d, variants.diamond_lattice_3d):
        for a in (1., 1e-6, 1000.):
            net = generate(spacing=a, grid_size=(2,2,2), radius=.01*a)
            current = labels(net,a)
            if baseline is None:
                baseline = current
            else:
                assert current == baseline


def test_manufacturing_square_diamond_preserves_original_shape_and_refuses_old_name():
    from fibernet.gen.manufacturing import PlanarManufacturingConfig, compile_planar
    from fibernet.core.structure_graph import StructureGraph
    kwargs = dict(grid_x=2, grid_y=2, n_pts_per_side=2, perturbation=.04, seed=11)
    with pytest.raises(ValueError, match="square_diamond"):
        compile_planar(PlanarManufacturingConfig(unit="kagome", **kwargs))
    actual = compile_planar(PlanarManufacturingConfig(unit="square_diamond", **kwargs))
    # Independent explicit geometry of the historical manufacturing cell.
    graph = StructureGraph(dimension=2, box_size=[10.,10.])
    for x,y in [(0,0),(10,0),(10,10),(0,10),(5,0),(10,5),(5,10),(0,5)]:
        graph.add_node([x,y])
    for u,v in [(0,4),(4,1),(1,5),(5,2),(2,6),(6,3),(3,7),(7,0),
                (4,5),(5,6),(6,7),(7,4)]:
        graph.add_edge(u,v,radius=.1)
    explicit = compile_planar(PlanarManufacturingConfig(unit="custom", base_graph=graph, **kwargs))
    assert (len(actual.positions),len(actual.edges)) == (201,264)
    np.testing.assert_array_equal(actual.positions, explicit.positions)
    np.testing.assert_array_equal(actual.edges, explicit.edges)
    assert actual.topology_id == explicit.topology_id
