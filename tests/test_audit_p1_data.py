"""Numerical data-contract regressions for the public FEM visualization and archives."""
import json
import numpy as np
import pytest

from fibernet import StructureGraph, FiberNetwork, SimResult, simulate, pattern_2d
from fibernet import Material, render_fem_stress
from fibernet.sim.fem import BeamFrameFEM


def bars(dim=2, scale=1, reverse=False):
    g = StructureGraph(dim, tolerance=1e-12)
    for x in (.10, .11, .13):
        g.add_node([scale*x] + [0.]*(dim-1))
    g.add_edge(0, 1, radius=.0005*scale)
    g.add_edge(1, 2, radius=.00025*scale)
    if reverse:
        d = g.to_dict()
        d['nodes'].reverse()
        g = StructureGraph.from_dict(d)
    fem = BeamFrameFEM(E=1e9/scale**2, nu=.3)
    x, e, r = g.to_numpy()
    f = np.zeros((3, dim))
    f[2, 0] = 1.
    solve = fem.solve_2d if dim == 2 else fem.solve_3d
    raw = solve(e.T, x[:, :dim], r, forces=f, fixed_nodes=[0], damping=0.)
    return g, fem, raw, x, e


@pytest.mark.parametrize('scale', [1., 1000.])
def test_render_preserves_stress_values_units_and_sorted_geometry(scale):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g, _, raw, x, e = bars(scale=scale, reverse=True)
    with pytest.warns(UserWarning, match='grip rows unavailable'):
        fig = render_fem_stress(g, raw, stress_type='axial', show_boundary=True)
    try:
        ax, cb = fig.axes
        np.testing.assert_allclose(ax.collections[0].get_segments(), (x[:, :2]+raw['u'][:, :2])[e])
        np.testing.assert_allclose(ax.collections[0].get_array(),
                                   1/(np.pi*np.array([.0005, .00025])**2)/scale**2)
        assert cb.get_ylabel() == 'Axial Stress'
        assert not ax.lines
    finally:
        plt.close(fig)
    with pytest.raises(ValueError, match='stress_type'):
        render_fem_stress(g, raw, stress_type='typo')
    with pytest.raises(ValueError, match='rows disagree'):
        render_fem_stress(g, raw, node_ids=list(g.nodes), edge_ids=list(g.edges))


def test_render_si_and_grips():
    import matplotlib.pyplot as plt
    g = pattern_2d(unit='square', grid=(2, 1), box=(.02, .01), radius=.0001,
                   material=Material(youngs_modulus=1e9, poissons_ratio=.3))
    fem = BeamFrameFEM(E=1e9, nu=.3)
    raw = fem.stretch_test(g, target_stretch=1.01, nonlinear=False,
                           material_mode='graph', length_unit='m',
                           grip_node_ids={'left': [0, 3], 'right': [4, 5]})
    fig = render_fem_stress(g, raw, stress_type='axial', show_boundary=True)
    try:
        ax, cb = fig.axes
        assert cb.get_ylabel() == 'Axial Stress (Pa)'
        pos = fem.graph_to_fem_input(g)['node_pos'][:, :2] + raw['u'][:, :2]
        actual = np.array([[line.get_xdata()[0], line.get_ydata()[0]] for line in ax.lines])
        np.testing.assert_allclose(actual, pos[raw['left_nodes']+raw['right_nodes']])
        assert [line.get_marker() for line in ax.lines] == ['s', 's', '^', '^']
    finally:
        plt.close(fig)


@pytest.mark.parametrize('record', [
    {'mode':'fem_beam_frame', 'energy':1., 'n_nodes':2, 'n_edges':1},
    {'schema':'fibernet-linear-conductance-v1', 'conductance':2.},
    {'network':{'generator':'random_straight_2d'}},
    {'nodes':[]}, {'crosslinks':[]}, {'foo':1}
])
def test_wrong_family_rejected_without_rewrite(tmp_path, record):
    path = tmp_path/'wrong.json'
    path.write_text(json.dumps(record))
    saved = path.read_bytes()
    for cls in (StructureGraph, FiberNetwork):
        with pytest.raises(ValueError):
            cls.load_json(path)
    assert path.read_bytes() == saved


def test_empty_and_legacy_native_files(tmp_path):
    path = tmp_path/'legacy.json'
    for cls, record in (
        (StructureGraph, {'nodes': [], 'edges': []}),
        (FiberNetwork, {'fibers': []}),
        (FiberNetwork, {'fibers': [], 'crosslinks': []}),
    ):
        path.write_text(json.dumps(record))
        assert isinstance(cls.load_json(path), cls)
        other = FiberNetwork if cls is StructureGraph else StructureGraph
        with pytest.raises(ValueError):
            other.load_json(path)


def test_attachments_and_snapshot(tmp_path):
    g = pattern_2d(unit='square', grid=(2, 1), box=(.02, .01), radius=.0001,
                   material=Material(youngs_modulus=1e9, poissons_ratio=.3))
    result = simulate(g, backend='fem', stretch_ratio=1.01, nonlinear=False,
                      material_mode='graph', length_unit='m',
                      grip_node_ids={'left':[0,3], 'right':[4,5]})
    path = tmp_path/'result.json'
    for detailed in (False, True):
        result.save(path, detailed=detailed)
        restored = SimResult.load(path)
        assert restored.max_force == pytest.approx(.31415926546)
        assert np.asarray(restored.metadata['reactions'])[
            np.isin(restored.metadata['node_ids'], [4,5]), 0].sum() == pytest.approx(.62831853092)
    edits = [
        ('reactions', lambda a:a['reactions'].pop()),
        ('edge_ids', lambda a:a['material_contract']['edge_ids'].reverse()),
        ('beam_resultants', lambda a:a['beam_resultants'].pop()),
        ('sigma_total', lambda a:a['sigma_total'].pop()),
        ('beam_energy', lambda a:a['beam_energy'].update(strain_energy=-1)),
        ('max_force', lambda a:a.pop('max_force')),
        ('displacements', lambda a:a['displacements'].pop()),
        ('sigma_bending', lambda a:a['sigma_bending'].__setitem__(0,float('nan'))),
        ('reactions', lambda a:a['reactions'][0].append(1.)),
    ]
    for field, edit in edits:
        payload = result.to_dict(detailed=True)
        payload = json.loads(json.dumps(payload, default=lambda v:v.tolist()))
        edit(payload)
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match=field):
            SimResult.load(path)


@pytest.mark.parametrize('dim',[2,3])
def test_raw_and_export_snapshot_detached(tmp_path,dim):
    g,fem,raw,_,_ = bars(dim)
    result = fem.to_sim_result(raw,g)
    raw['u'][:,:dim] *= 1000
    raw['edge_forces'] *= 1000
    raw['sigma_axial'] *= 1e-6
    raw['reactions'][:] = 0
    d = result.to_dict(detailed=True)
    d['node_ids'].reverse()
    d['edge_ids'].reverse()
    d['beam_resultants'][:] = 0
    np.testing.assert_allclose(result.edge_forces,[1,1])
    np.testing.assert_allclose(result.metadata['beam_resultants'][:,0],[1,1])
    assert result.metadata['node_ids'] == [0,1,2]
    assert result.metadata['edge_ids'] == [0,1]
    assert result.displacements[-1,0] == pytest.approx(.000114591559026)
    assert result.metadata['sigma_axial'][-1] == pytest.approx(1/(np.pi*.00025**2))
    assert result.metadata['reactions'][0,0] == pytest.approx(-1.)
    path=tmp_path/'snapshot.json'
    result.save(path,detailed=True)
    reloaded=SimResult.load(path)
    np.testing.assert_allclose(reloaded.metadata['beam_resultants'],result.metadata['beam_resultants'])


def test_historical_missing_force_distinct_from_measured_zero(tmp_path):
    path=tmp_path/'legacy.json'
    payload={'mode':'fem_beam_frame','energy':1.,'n_nodes':2,'n_edges':1,
             'edge_forces': [[-2.,3.,4.]],'edge_stretches':[]}
    path.write_text(json.dumps(payload))
    result=SimResult.load(path)
    assert result.max_force is None
    assert 'max_force' not in result.to_dict()
    result.save(path,detailed=True)
    assert SimResult.load(path).max_force is None
    payload['max_force']=0.
    path.write_text(json.dumps(payload))
    assert SimResult.load(path).max_force == 0.


def test_late_graph_heterogeneous_material_map(tmp_path):
    g, fem, _, _, _ = bars()
    inp = fem.graph_to_fem_input(g)
    raw = fem.solve_2d(inp['edge_index'], inp['node_pos'], inp['radii'],
                       forces=np.array([[0., 0.], [0., 0.], [1., 0.]]),
                       fixed_nodes=[0], damping=0.,
                       edge_materials=[Material(youngs_modulus=1e9),
                                       Material(youngs_modulus=2e9)])
    result = fem.to_sim_result(raw)
    path = tmp_path/'late.json'
    result.save(path, detailed=True)
    loaded = SimResult.load(path)
    loaded.compute_detailed(g)
    assert loaded.metadata['material_contract']['edge_ids'] == loaded.metadata['edge_ids']
    loaded.save(path, detailed=True)
    assert SimResult.load(path).metadata['material_contract']['edge_ids'] == [0, 1]
