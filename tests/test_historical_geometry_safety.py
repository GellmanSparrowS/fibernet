"""Focused regression gates for historical graph projections."""
import numpy as np
import pytest

from fibernet.analysis.graph_features_3d import GraphFeatureExtractor3D
from fibernet.core.fiber import Fiber
from fibernet.core.network import Crosslink, FiberNetwork


def test_unlinked_fiber_network_geometry_preserves_heterogeneous_radii():
    fibers = [
        Fiber(centerline=np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0]]), radius=.125),
        Fiber(centerline=np.array([[1., 1, 1.], [0., 1, 1.]]), radius=.25),
    ]
    net = FiberNetwork(dimension=3, fibers=fibers)
    ext = GraphFeatureExtractor3D()
    result = ext.extract(net)
    area = 2*np.pi*(.125*2 + .25)
    volume = np.pi*(.125**2*2 + .25**2)
    assert result["total_length"] == pytest.approx(3)
    assert result["n_components"] == 2
    assert result["surface_area_approx"] == pytest.approx(area)
    assert result["volume_fraction"] == pytest.approx(volume)
    assert sorted(data["radius"] for _, _, data in ext._to_nx(net).edges(data=True)) == [.125, .125, .25]


@pytest.mark.parametrize("kind", ["welded", "contact"])
def test_linked_fiber_network_requires_explicit_topology(kind):
    fibers = [
        Fiber(centerline=np.array([[0., 0, 0], [1., 1, 0]]), radius=.125),
        Fiber(centerline=np.array([[0., 1, 0], [1., 0, 0]]), radius=.25),
    ]
    net = FiberNetwork(dimension=3, fibers=fibers)
    net.add_crosslink(Crosslink(fiber_i=0, fiber_j=1, param_i=.5, param_j=.5,
                                position=np.array([.5, .5, 0.]), crosslink_type=kind))
    before = net.to_dict()
    with pytest.raises(ValueError, match="explicit topology conversion"):
        GraphFeatureExtractor3D().extract(net)
    assert net.to_dict() == before


@pytest.mark.parametrize("scale", [1e-6, 1., 1e3])
@pytest.mark.parametrize("height", [None, 2.])
def test_weld_planar_crossing_keeps_height_and_cross_sections(scale, height):
    import networkx as nx
    from fibernet.graph.weld import weld_graph, find_intersections
    g = nx.Graph()
    for node, p in enumerate([[0, 0], [1, 1], [0, 1], [1, 0]]):
        g.add_node(node, pos=tuple(scale*np.array(p if height is None else p+[height])))
    g.add_edge(0, 1, radius=.125*scale, youngs_modulus=13.)
    g.add_edge(2, 3, radius=.25*scale, youngs_modulus=17.)
    assert len(find_intersections(g)) == 2
    result = weld_graph(g, tolerance=1e-8*scale)
    assert (result.number_of_nodes(), result.number_of_edges()) == (5, 4)
    crossing, = set(result) - set(g)
    target = [.5, .5] if height is None else [.5, .5, height]
    np.testing.assert_allclose(np.array(result.nodes[crossing]["pos"])/scale, target)
    for outer in range(4):
        data = result.edges[outer, crossing]
        assert data["radius"] == (.125 if outer < 2 else .25)*scale
        assert data["youngs_modulus"] == (13. if outer < 2 else 17.)
    assert g.number_of_edges() == 2


def test_weld_rejects_projected_crossing_between_distinct_heights():
    import networkx as nx
    from fibernet.graph.weld import weld_graph, find_intersections
    g = nx.Graph()
    for node, p in enumerate([[0, 0, 1], [1, 1, 1], [0, 1, 2], [1, 0, 2]]):
        g.add_node(node, pos=p)
    g.add_edges_from([(0, 1), (2, 3)])
    for method in (weld_graph, find_intersections):
        with pytest.raises(ValueError, match="nonplanar"):
            method(g)
    assert g.number_of_edges() == 2


def test_weld_rejects_ambiguous_split_attributes():
    import networkx as nx
    from fibernet.graph.weld import weld_graph
    g = nx.Graph()
    for node, p in enumerate([[0, 0], [1, 1], [0, 1], [1, 0]]):
        g.add_node(node, pos=p)
    g.add_edge(0, 1, length=2.)
    g.add_edge(2, 3)
    with pytest.raises(ValueError, match="defined weld inheritance"):
        weld_graph(g)
