"""FEM applicability warnings follow the selected model, not the facade.

Dispatch checks use inert solve methods. State checks reuse a two-node beam;
none of these checks qualifies large-deformation equilibrium.
"""
import warnings

import numpy as np
import pytest

import fibernet as fn
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from test_fem_linear_diagnostics import sparse_graph


@pytest.mark.parametrize('dim,ratio,nonlinear', [
    (2, 1.01, None), (2, 1.01, False), (2, .99, np.bool_(False)),
    (2, np.nextafter(1.3, 1.), None), (2, 1.3, None), (2, 1.3, False),
    (3, 1.01, None), (3, 1.01, False), (3, .7, False),
])
def test_linear_only_dispatch(monkeypatch, dim, ratio, nonlinear):
    graph = sparse_graph(dim)
    calls = []
    sentinel = {'u': np.zeros((graph.num_nodes, 3 if dim == 2 else 6))}
    for name in ('solve_2d', 'solve_2d_nonlinear', 'solve_3d'):
        def inert(*args, _name=name, **kwargs):
            calls.append((_name, kwargs))
            return sentinel
        monkeypatch.setattr(BeamFrameFEM, name, inert)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = BeamFrameFEM().stretch_test(
            graph, target_stretch=ratio, dim=dim, nonlinear=nonlinear)
    assert result is sentinel
    assert [name for name, kwargs in calls] == [f'solve_{dim}d']
    assert calls[0][1]['deduplicate'] is False
    assert not caught


@pytest.mark.parametrize('kwargs,error', [
    ({'dim': 3, 'nonlinear': True}, NotImplementedError),
    ({'dim': 2, 'nonlinear': True}, NotImplementedError),
    ({'dim': 2, 'target_stretch': 2.}, NotImplementedError),
    ({'dim': 3, 'target_stretch': .5}, NotImplementedError),
    ({'dim': 2, 'nonlinear': 'yes'}, TypeError),
    ({'dim': 2, 'target_stretch': np.nan}, ValueError),
    ({'dim': 4}, ValueError),
])
def test_invalid_requests_do_not_issue_applicability_warning(monkeypatch, kwargs, error):
    def unexpected(*args, **kw):
        pytest.fail('invalid request reached graph preparation or a solver')
    monkeypatch.setattr(BeamFrameFEM, 'graph_to_fem_input', unexpected)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(error):
            BeamFrameFEM().stretch_test(sparse_graph(2), **kwargs)
    assert not caught


@pytest.mark.parametrize('nonlinear,ratio,error', [
    (None,None,ValueError), (True,1.01,NotImplementedError),
    (False,2.,NotImplementedError), (False,1.01,None),
])
def test_public_route_rejects_or_preserves_available_results(tmp_path, nonlinear, ratio, error):
    graph = sparse_graph(2)
    before = graph.to_dict()
    options = dict(backend='fem', nonlinear=nonlinear, E=1000., nu=.3)
    if ratio is not None:
        options['stretch_ratio'] = ratio
    if error:
        with pytest.raises(error):
            fn.simulate(graph, **options)
        assert graph.to_dict() == before
        return
    result = fn.simulate(graph, **options)
    assert graph.to_dict() == before
    path = tmp_path / 'result.json'
    result.save(path, detailed=True)
    restored = fn.SimResult.load(path)
    for current in (result, restored):
        assert current.metadata['energy_kind'] == 'axial_stress_proxy'
        assert current.metadata['numerical_diagnostics']['physical_equilibrium'] == 'not_evaluated'
        assert current.metadata['reactions'] is not None
        assert 'solver_status' not in current.metadata
    np.testing.assert_array_equal(result.displacements, restored.displacements)
    np.testing.assert_array_equal(result.edge_forces, restored.edge_forces)


@pytest.mark.parametrize('name', [
    'examples/README.md', 'PYPI_README.md', 'docs/quickstart.rst',
    'docs/API_LAYERS.md', 'docs/METHODS_BEAM_FEM_CONTRACT.md',
])
def test_introductory_fem_calls_are_explicit_and_parse(name):
    import ast
    from pathlib import Path
    import re
    import textwrap

    source = (Path(__file__).parents[1] / name).read_text(encoding='utf-8')
    if name.endswith('.rst'):
        blocks = [textwrap.dedent(block) for block in re.findall(
            r'\.\. code-block:: python\n\n((?:(?:   [^\n]*|)\n)+)', source)]
    else:
        blocks = re.findall(r'```python\n(.*?)```', source, re.S)
    calls = []
    for block in blocks:
        for node in ast.walk(ast.parse(block)):
            if not isinstance(node, ast.Call):
                continue
            keywords = {key.arg: key.value for key in node.keywords}
            backend = keywords.get('backend')
            if not isinstance(backend, ast.Constant) or backend.value != 'fem':
                continue
            calls.append(node)
            assert ast.literal_eval(keywords['stretch_ratio']) == 1.01
            assert ast.literal_eval(keywords['nonlinear']) is False
            assert ast.literal_eval(keywords['E']) == 1e9
            assert ast.literal_eval(keywords['nu']) == .3
            assert 'strain' not in keywords
    assert calls, name
    assert 'coordinates and radius in m; E in Pa; forces in N' in source
