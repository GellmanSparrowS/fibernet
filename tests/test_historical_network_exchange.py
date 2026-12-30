"""Historical P0 endpoint, legacy label and native JSON writer reproduction."""
from copy import deepcopy
import json
import numpy as np
import pytest
from fibernet import Fiber, FiberNetwork, api
from fibernet.core.network import Crosslink
from fibernet.gen._fixes import _edges_to_network_safe
from fibernet.gen.unified import lattice_3d


def assert_endpoint_positions(net):
    for cl in net.crosslinks:
        for row, param in ((cl.fiber_i, cl.param_i), (cl.fiber_j, cl.param_j)):
            fiber = net.fibers[row]
            assert param in (0., 1.)
            point = (1.-param)*fiber.start_point + param*fiber.end_point
            np.testing.assert_array_equal(point, cl.position)


@pytest.mark.parametrize("create", [lattice_3d, lambda **kw: api.create("lattice_3d", **kw)])
def test_unified_cubic_public_shared_endpoint_parameters(create):
    net = create(topology="cubic", cell_size=2., grid_size=(1,1,1), radius=.2, seed=1)
    assert (net.num_fibers, net.num_crosslinks) == (12,24)
    assert_endpoint_positions(net)


def test_legacy_3d_shared_endpoint_orientation_filters_and_parallel_edges():
    nodes = {'o':(0,0,0), 'a':(2,0,0), 'b':(0,3,0), 'c':(0,0,0)}
    edges = [('o','c'), ('o','a'), ('a','o'), ('o','a'), ('b','o'), ('a','a')]
    net = _edges_to_network_safe(nodes, edges, radius=.2, dimension=3)
    assert (net.num_fibers, net.num_crosslinks) == (4,9)
    assert_endpoint_positions(net)
    found = [(c.fiber_i,c.fiber_j,c.param_i,c.param_j) for c in net.crosslinks]
    assert found == [
        (0,1,0.,1.), (0,2,0.,0.), (0,3,0.,1.),
        (1,2,1.,0.), (1,3,1.,1.), (2,3,0.,1.),
        (0,1,1.,0.), (0,2,1.,1.), (1,2,0.,1.),
    ]


def fixture():
    a = 2**54 + 7
    fibers = [
        Fiber(centerline=np.array([[0.,0,0],[1.,0,0]]), fiber_id=a, radius=.1),
        Fiber(centerline=np.array([[1.,0,0],[1.,1,0]]), fiber_id=a-5, radius=.2),
        Fiber(centerline=np.array([[1.,1,0],[1.,1,1]]), fiber_id=a, radius=.3),
    ]
    links = [Crosslink(fiber_i=0,fiber_j=1,param_i=1.,param_j=0.,position=np.array([1.,0,0])),
             Crosslink(fiber_i=1,fiber_j=2,param_i=1.,param_j=0.,position=np.array([1.,1,0]))]
    return FiberNetwork(fibers=fibers,crosslinks=links)


def test_sparse_duplicate_and_above_binary64_exact_labels_native_roundtrip(tmp_path):
    net = fixture()
    expected = deepcopy(net.to_dict())
    path = tmp_path/"network.json"
    net.save_json(path)
    for restored in (FiberNetwork.from_dict(deepcopy(expected)), FiberNetwork.load_json(path), api.load(path)):
        assert restored.to_dict() == expected
        assert [f.fiber_id for f in restored.fibers] == [2**54+7, 2**54+2, 2**54+7]
        assert_endpoint_positions(restored)
    assert net.to_dict() == expected
    missing = deepcopy(expected)
    del missing["fibers"][0]["fiber_id"]
    with pytest.raises(KeyError, match="fiber_id"):
        FiberNetwork.from_dict(missing)


@pytest.mark.parametrize("scope", ["network", "material", "section"])
@pytest.mark.parametrize("collision", [{1:"int", "1":"text"}, {True:"bool", "true":"str"},
                                        {None:"none", "null":"text"}, {1.5:"float", "1.5":"str"}])
def test_duplicate_coerced_json_keys_rejected_before_touching_destination(scope, collision, tmp_path):
    net = fixture()
    path = tmp_path/"network.json"
    new_path = tmp_path/"new.json"
    net.save_json(path)
    original = path.read_bytes()
    target = {"network":net.metadata,"material":net.fibers[0].material.extra,
              "section":net.fibers[0].cross_section_params}[scope]
    target["nested"] = [collision]
    for destination in (path,new_path):
        with pytest.raises(ValueError, match="duplicate JSON object key"):
            net.save_json(destination)
    assert path.read_bytes() == original and not new_path.exists()
    assert FiberNetwork.load_json(path).to_dict() == api.load(path).to_dict()


def test_valid_json_coercion_and_legacy_infinity_keep_existing_writer(tmp_path):
    net = fixture()
    net.metadata["nested"] = {1:"allowed", True:"same numeric key"}
    path = tmp_path/"network.json"
    net.save_json(path)
    expected = json.loads(json.dumps(net.to_dict()))
    assert FiberNetwork.load_json(path).to_dict() == expected
    assert api.load(path).to_dict() == expected
