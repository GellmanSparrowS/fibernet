"""Stable-ID 3-D applied moment controls."""

import json

import numpy as np
import pytest

from fibernet import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim import prepare_nodal_controls


_ROOT, _TIP = 2**54 + 21, 2**54 + 3
_X = np.array([2., 1., 2.]) / 3
_Y = np.array([-1., 2., 0.]) / np.sqrt(5)
_Z = np.cross(_X, _Y)
_L = .45
_R = .021


def _graph(reverse=False):
    nodes = [{"id": _ROOT, "position": [0., 0., 0.]},
             {"id": _TIP, "position": (_L * _X).tolist()}]
    return StructureGraph.from_dict({
        "dimension": 3,
        "nodes": nodes[::-1] if reverse else nodes,
        "edges": [{"id": 2**55+1, "node_i": _ROOT, "node_j": _TIP, "radius": _R}],
    })


@pytest.mark.parametrize("reverse", [False, True])
def test_sparse_moments_follow_stable_ids_and_preserve_work(reverse):
    g = _graph(reverse)
    load = .008*_Z + .002*_X
    p = prepare_nodal_controls(g, fixed_node_ids=[np.int64(_ROOT)],
                               forces_by_id={_TIP:.05*_Y},
                               moments_by_id={np.int64(_TIP):load})
    assert p.node_ids == ((_TIP, _ROOT) if reverse else (_ROOT, _TIP))
    rows = {nid: i for i, nid in enumerate(p.node_ids)}
    kw = p.fem_kwargs(g)
    np.testing.assert_array_equal(kw["moments"][rows[_TIP]], load)
    np.testing.assert_array_equal(kw["moments"][rows[_ROOT]], 0.)
    payload = json.loads(json.dumps(p.to_dict(), allow_nan=False))
    assert payload["schema"] == "fibernet.nodal_controls/2"
    assert payload["node_ids"] == list(p.node_ids)
    np.testing.assert_array_equal(payload["moments"], kw["moments"])

    E = 230e6
    beam = BeamFrameFEM(E, .3)
    xyz = np.array([g.nodes[i].position for i in p.node_ids])
    out = beam.solve_3d(np.array([[rows[_ROOT]], [rows[_TIP]]]), xyz, np.array([_R]), damping=0., **kw)
    i = np.pi*_R**4/4
    v = .05*_L**3/(3*E*i) + .008*_L**2/(2*E*i)
    theta = .05*_L**2/(2*E*i) + .008*_L/(E*i)
    torsion = .002*_L/(2*beam.G*i)
    np.testing.assert_allclose(out["u"][rows[_TIP], :3], v*_Y, rtol=2e-10, atol=1e-14)
    np.testing.assert_allclose(out["u"][rows[_TIP], 3:], theta*_Z + torsion*_X, rtol=2e-10, atol=1e-14)
    np.testing.assert_allclose(out["reactions"][rows[_ROOT], 3:],
                               -(.05*_L+.008)*_Z - .002*_X, rtol=2e-10, atol=1e-14)
    expected_work = .05*v + .008*theta + .002*torsion
    work = np.sum(kw["forces"]*out["u"][:, :3] + kw["moments"]*out["u"][:, 3:])
    np.testing.assert_allclose(work, expected_work, rtol=2e-10, atol=0.)

    kw["moments"][:] = 98.
    load[:] = 57.
    np.testing.assert_array_equal(p.fem_kwargs(g)["moments"], payload["moments"])
    with pytest.raises(ValueError, match="graph changed"):
        p.fem_kwargs(_graph(not reverse))


def test_omitted_moments_keeps_legacy_format_and_explicit_empty_is_3d_only():
    g = _graph()
    before = prepare_nodal_controls(g)
    assert before.to_dict()["schema"] == "fibernet.nodal_controls/1"
    assert "moments" not in before.to_dict()
    assert set(before.fem_kwargs(g)) == {"fixed_nodes", "forces"}
    assert set(before.taichi_kwargs(g)) == {"fixed_nodes", "external_force"}

    explicit = prepare_nodal_controls(g, moments_by_id={})
    assert explicit.to_dict()["schema"] == "fibernet.nodal_controls/2"
    np.testing.assert_array_equal(explicit.fem_kwargs(g)["moments"], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="Taichi.*moments"):
        explicit.taichi_kwargs(g)
    with pytest.raises(ValueError, match="dimension=3"):
        prepare_nodal_controls(g, dimension=2, moments_by_id={})


@pytest.mark.parametrize("mapping", [
    [], {_TIP+1:[0, 0, 1]}, {True:[0, 0, 1]}, {str(_TIP):[0, 0, 1]},
    {_TIP:[1, True, 3]}, {_TIP:[1, "2", 3]}, {_TIP:[1, 2]},
    {_TIP:[1, 2, np.nan]}, {_TIP:[1, 2, complex(1)]},
    {_TIP:np.ma.array([1, 2, 3], mask=[False, True, False])},
])
def test_invalid_moment_inputs_fail_during_control_preparation(mapping):
    with pytest.raises(ValueError, match="moment"):
        prepare_nodal_controls(_graph(), moments_by_id=mapping)


@pytest.mark.parametrize("as_tuple", [False, True])
def test_masked_row_cannot_apply_its_raw_backing_moment(as_tuple):
    masked = np.ma.array([7., 2., 3.], mask=[True, False, False])
    moments = [[0., 0., 0.], masked]
    if as_tuple:
        moments = tuple(moments)
    xyz = np.array([[0., 0., 0.], [1., 0., 0.]])
    with pytest.raises(ValueError, match="moments must not be masked"):
        BeamFrameFEM().solve_3d(np.array([[0], [1]]), xyz, np.array([.03]),
                                fixed_nodes=[0], moments=moments)
