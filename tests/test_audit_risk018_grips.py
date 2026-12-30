"""Automatic tie diagnostics, actual stable grip IDs, and explicit fixtures."""
import warnings
from itertools import permutations
import numpy as np
import pytest
import fibernet as fn
from fibernet.sim.accelerated import _partial_boundary_ties, _get_boundary_indices
from fibernet.sim.fem import BeamFrameFEM

IDS = [2**54+3, 2**54+8, 2**54+25, 2**54+63]


def specimen(order):
    g = fn.StructureGraph(2)
    for p in ((0,0),(0,1),(2,0),(2,1)):
        g.add_node(p)
    for i,j,r in [(0,2,.03),(1,3,.07),(0,1,.05),(2,3,.05),(0,3,.04)]:
        g.add_edge(i,j,radius=r)
    d = g.to_dict()
    for node in d['nodes']:
        node['id'] = IDS[node['id']]
    for edge in d['edges']:
        edge['node_i'] = IDS[edge['node_i']]
        edge['node_j'] = IDS[edge['node_j']]
    d['next_node_id'] = max(IDS)+1
    d['nodes'] = [d['nodes'][i] for i in order]
    return fn.StructureGraph.from_dict(d)


def historical_orders():
    # Legacy argsort ties are not frozen across NumPy versions.
    positions = np.array([[0.,0.],[0.,1.],[2.,0.],[2.,1.]])
    result = {}
    for order in permutations(range(4)):
        p = positions[list(order)]
        x_order = np.argsort(p[:,0])
        bottom = order[np.argsort(p[:,1])[0]]
        if order[x_order[0]] == bottom == 0:
            result.setdefault(order[x_order[-1]], order)
    assert {2,3}.issubset(result)
    return (result[3], result[2])


def test_fem_tied_grips_trace_and_explicit_replay(tmp_path):
    results = []
    explicit = []
    for i, order in enumerate(historical_orders()):
        g = specimen(order)
        opts = dict(backend='fem', nonlinear=False, E=1e6, nu=.3, stretch_ratio=1.01)
        with pytest.raises(ValueError, match='Automatic FEM grips split tied'):
            fn.simulate(g, **opts)
        actual = {'left': [IDS[0]], 'right': [IDS[3] if i == 0 else IDS[2]]}
        r = fn.simulate(g, **opts, grip_node_ids=actual)
        protocol = r.metadata['stretch_protocol']
        assert protocol['partial_boundary_ties'] == []
        assert protocol['grip_selection'] == 'explicit'
        assert protocol['grip_node_ids'] == actual
        by_id = dict(zip(r.metadata['node_ids'], r.displacements))
        np.testing.assert_allclose(by_id[actual['left'][0]], [0.,0.,0.])
        np.testing.assert_allclose(by_id[actual['right'][0]], [.02,0.,0.])
        payload = r.to_dict()
        payload['stretch_protocol']['grip_node_ids']['left'].clear()
        assert protocol['grip_node_ids']['left'] == [IDS[0]]
        path = tmp_path/f'result-{i}.json'
        r.save(path, detailed=True)
        assert fn.SimResult.load(path).metadata['stretch_protocol'] == protocol
        results.append(r)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            x = fn.simulate(g, **opts, grip_node_ids={'left':[IDS[0]],'right':[IDS[3]]})
        assert not any('split tied' in str(w.message) for w in seen)
        assert x.metadata['stretch_protocol']['grip_selection'] == 'explicit'
        assert x.metadata['stretch_protocol']['partial_boundary_ties'] == []
        explicit.append(x)
    # Different explicitly specified grips are physically different tests.
    assert abs(results[0].max_force/results[1].max_force - 1.) > .1
    assert explicit[0].max_force == pytest.approx(explicit[1].max_force, rel=1e-13)
    for name in ('edge_forces','displacements','reactions'):
        ids = 'edge_ids' if name == 'edge_forces' else 'node_ids'
        get = lambda result: result.metadata[name] if name == 'reactions' else getattr(result, name)
        a = dict(zip(explicit[0].metadata[ids],get(explicit[0])))
        b = dict(zip(explicit[1].metadata[ids],get(explicit[1])))
        np.testing.assert_allclose([a[i] for i in a],[b[i] for i in a],rtol=1e-12,atol=1e-14)


def test_complete_tie_selected_no_cutoff_warning():
    g=specimen((0,1,2,3))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        r=BeamFrameFEM(E=1e6).stretch_test(g, target_stretch=1.01, nonlinear=False,pct=.5)
    assert not any('split tied' in str(w.message) for w in seen)
    assert r['stretch_protocol']['partial_boundary_ties'] == []
    assert len(r['left_nodes']) == len(r['right_nodes']) == 2


def test_bottom_single_anchor_partial_tie():
    pos=np.array([[0,0],[1,0],[2,1],[3,1]])
    b=_get_boundary_indices(pos,pct=.5)
    assert len(b['bottom'])==2
    assert _partial_boundary_ties(pos,{'left':b['left'],'right':b['right'],'bottom':b['bottom'][:1]}) == ['bottom']


def test_spring_tied_grips_and_explicit_dynamics_replay():
    pytest.importorskip('taichi')
    results=[]
    dynamics=[]
    for i,order in enumerate(historical_orders()):
        g=specimen(order)
        with pytest.warns(UserWarning,match='Automatic spring grips split tied'):
            r=fn.simulate(g, backend='spring', stretch_ratio=1.01, num_steps=2300,
                          num_threads=1, stiffness=80000.)
        p=r.metadata['stretch_protocol']
        assert p['partial_boundary_ties'] == ['left','right','bottom']
        assert p['fixed_node_ids']==[IDS[0]]
        assert p['loaded_node_ids']==[IDS[3] if i == 0 else IDS[2]]
        assert p['grip_selection']=='automatic'
        results.append(r)
        rows={nid:idx for idx,nid in enumerate(g.nodes)}
        d=fn.simulate(g,mode='dynamics',backend='spring',num_steps=2300,
                      num_threads=1,stiffness=80000.,dt=1e-5,fixed_nodes=[rows[IDS[0]]],
                      displacement_schedule={rows[IDS[3]]:[(0,[0.,0.,0.]),(460,[.02,0.,0.])]})
        dynamics.append(d)
    assert results[0].max_force == pytest.approx(640.634918135401,rel=1e-7)
    assert results[1].max_force == pytest.approx(800.,rel=1e-7)
    assert dynamics[0].max_force == pytest.approx(results[0].max_force,rel=1e-7)
    assert dynamics[1].max_force == pytest.approx(dynamics[0].max_force,rel=1e-7)
