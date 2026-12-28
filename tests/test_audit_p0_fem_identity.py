import json
import numpy as np
import pytest
from fibernet import StructureGraph, SimResult
from fibernet.sim import prepare_nodal_controls
from fibernet.sim.fem import BeamFrameFEM


def specimen(dim, reorder=False, angled=False):
    g = StructureGraph(dim, tolerance=1e-12)
    direction = np.array([.6, .8] if angled else [1., 0.])
    if dim == 3:
        direction = np.r_[direction, 0.]
    origin = np.array([.1, -.07] + ([.12] if dim == 3 else []))
    for s in (0., .01, .03):
        g.add_node(origin + s * direction)
    g.add_edge(0, 1, radius=.0005)
    g.add_edge(1, 2, radius=.00025)
    data = g.to_dict()
    m = {0: 100, 1: 5, 2: 501}
    for node in data['nodes']:
        node['id'] = m[node['id']]
    for i, edge in enumerate(data['edges']):
        edge.update(id=19 + i * 100, node_i=m[edge['node_i']], node_j=m[edge['node_j']])
    data['next_node_id'] = 1000
    data['next_edge_id'] = 1000
    if reorder:
        data['nodes'].reverse()
        data['edges'].reverse()
    return StructureGraph.from_dict(data), direction


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('reorder', [False, True])
def test_prepared_fem_geometry_row_identity(dim, reorder):
    g, direction = specimen(dim, reorder, angled=True)
    fem = BeamFrameFEM(E=1e9, nu=.3)
    solve = fem.solve_2d if dim == 2 else fem.solve_3d
    ctrl = prepare_nodal_controls(g, fixed_node_ids=[100], forces_by_id={501: direction}, dimension=dim)
    q = fem.graph_to_fem_input(g, dim=dim)
    paired = solve(q['edge_index'], q['node_pos'], q['radii'], damping=0., **ctrl.fem_kwargs(g))
    x, e, r = g.to_numpy()
    # to_numpy sorts node IDs, while the default controls follow insertion.
    assert sorted(g.nodes) != list(g.nodes)
    with pytest.raises(ValueError, match='geometry row order'):
        solve(e.T, x[:, :dim], r, damping=0., **ctrl.fem_kwargs(g))
    result = solve(e.T, x[:, :dim], r, damping=0., **ctrl.fem_kwargs(g, node_ids=sorted(g.nodes)))
    mapped = fem.to_sim_result(result, g, node_ids=sorted(g.nodes), edge_ids=list(g.edges))
    direct = fem.to_sim_result(paired, g)
    expected = .01/(1e9*np.pi*.0005**2) + .02/(1e9*np.pi*.00025**2)
    np.testing.assert_allclose(mapped.edge_forces, [1., 1.], atol=1e-10)
    np.testing.assert_allclose(mapped.max_displacement, expected, rtol=1e-10)
    np.testing.assert_allclose(mapped.max_displacement, direct.max_displacement, rtol=1e-10)
    for ids in ([100, 100, 501], [100, 5, 999]):
        with pytest.raises(ValueError):
            ctrl.fem_kwargs(g, node_ids=ids)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('reorder', [False, True])
def test_graph_free_fem_coordinates_roundtrip(dim, reorder, tmp_path):
    g, direction = specimen(dim, reorder, angled=True)
    fem = BeamFrameFEM(E=1e9, nu=.3)
    q = fem.graph_to_fem_input(g, dim=dim)
    ctrl = prepare_nodal_controls(g, fixed_node_ids=[100], forces_by_id={501: direction}, dimension=dim)
    solve = fem.solve_2d if dim == 2 else fem.solve_3d
    raw = solve(q['edge_index'], q['node_pos'], q['radii'], damping=0., **ctrl.fem_kwargs(g))
    early = fem.to_sim_result(raw, g)
    bare = fem.to_sim_result(raw)
    assert bare.deformed_positions is None
    assert 'deformed_positions' not in bare.to_dict(detailed=True)
    path = tmp_path/'bare.json'
    bare.save(path, detailed=True)
    loaded = SimResult.load(path)
    for result in [bare, loaded]:
        result.compute_detailed(g)
        np.testing.assert_allclose(result.deformed_positions, early.deformed_positions)
        np.testing.assert_allclose(result.edge_stretches, early.edge_stretches)
        assert result.metadata['node_ids'] == list(g.nodes)
    wrong = StructureGraph.from_dict(g.to_dict())
    wrong.nodes[100].position[0] += .001
    with pytest.raises(ValueError, match='cannot confirm'):
        fem.to_sim_result(raw).compute_detailed(wrong)
    # Without detailed displacements, there is no coordinate reconstruction.
    summary = tmp_path/'summary.json'
    fem.to_sim_result(raw).save(summary)
    with pytest.raises((ValueError,), match='unavailable'):
        SimResult.load(summary).compute_detailed(g)
    # Legacy graph-free files cannot safely attest their coordinate semantics.
    historical = fem.to_sim_result(raw)
    historical.metadata.pop('coordinate_status')
    historical.metadata.pop('reference_geometry_digest')
    historical.deformed_positions = historical.displacements.copy()
    with pytest.raises(ValueError, match='historical FEM coordinate provenance'):
        historical.compute_detailed(g)


def test_late_reference_can_use_explicit_reordered_maps():
    g, direction = specimen(3, reorder=True, angled=True)
    fem = BeamFrameFEM(E=1e9, nu=.3)
    q = fem.graph_to_fem_input(g, dim=3)
    ctrl = prepare_nodal_controls(g, fixed_node_ids=[100], forces_by_id={501: direction})
    raw = fem.solve_3d(q['edge_index'], q['node_pos'], q['radii'], damping=0., **ctrl.fem_kwargs(g))
    bare = fem.to_sim_result(raw)
    data = g.to_dict()
    data['nodes'].reverse()
    data['edges'].reverse()
    other = StructureGraph.from_dict(data)
    with pytest.raises(ValueError, match='cannot confirm'):
        bare.compute_detailed(other)
    bare.metadata.update(node_ids=list(g.nodes), edge_ids=list(g.edges))
    bare.compute_detailed(other)
    np.testing.assert_allclose(bare.deformed_positions, fem.to_sim_result(raw, g).deformed_positions)


@pytest.mark.parametrize('shift', [0., 10.])
def test_zero_force_late_reference_is_absolute(shift):
    g = StructureGraph(3, tolerance=1e-12)
    g.add_node([shift, 0., 0.]); g.add_node([shift+1., 1., 0.])
    g.add_edge(0, 1, radius=.05)
    fem = BeamFrameFEM(E=1e9, nu=.3)
    ctl = prepare_nodal_controls(g, fixed_node_ids=[0])
    q = fem.graph_to_fem_input(g, dim=3)
    raw = fem.solve_3d(q['edge_index'], q['node_pos'], q['radii'], damping=0., **ctl.fem_kwargs(g))
    result = fem.to_sim_result(raw)
    result.compute_detailed(g)
    np.testing.assert_array_equal(result.deformed_positions, q['node_pos'])
    np.testing.assert_allclose(result.edge_stretches, [1.])
