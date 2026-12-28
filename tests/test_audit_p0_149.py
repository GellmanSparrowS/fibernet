"""Real Taichi input-domain regressions (masked material/loads, raw row indices)."""
import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.accelerated import (
    TaichiEngine, _normalize_spring_stiffness, _prepare_displacement_schedule,
)


@pytest.fixture(scope='module')
def engine():
    pytest.importorskip('taichi')
    return TaichiEngine(arch='cpu', num_threads=1)


def _rod():
    g = StructureGraph(dimension=3)
    g.add_node([0.,0.,0.]); g.add_node([1.,0.,0.]); g.add_edge(0,1)
    return g


def _rod_run(engine, **kw):
    controls = dict(fixed_nodes=[0], displacement_schedule={1:[(2,[.1,0.,0.]),(0,[0.,0.,0.])]},
                    spring_k=10., num_steps=2, save_interval=1, dt=.01, dashpot=0., drag=0.)
    controls.update(kw)
    return engine.dynamics(_rod(), **controls)


@pytest.mark.parametrize('k', [np.ma.array(1., mask=True), np.ma.array([100.], mask=[True]),
                              np.ma.array([10.], mask=[False]), [np.ma.masked]])
def test_masked_stiffness_rejected(engine, k):
    with pytest.raises(ValueError, match='masked'):
        _rod_run(engine, spring_k=k)
    with pytest.raises(ValueError, match='masked'):
        _rod_run(engine, spring_k=None, stiffness=k)


@pytest.mark.parametrize('schedule', [
    {1:[(0,[0.,0.,0.]),(2,np.ma.array([-.1,0.,0.], mask=[True,False,False]))]},
    {1:[(0,[0.,0.,0.]),(2,[np.ma.masked,0.,0.])]},
    {1:[(np.ma.array(2.,mask=True),[.1,0.,0.])]},
    {1:[(np.ma.array(2.,mask=False),[.1,0.,0.])]},
])
def test_masked_schedule_rejected(engine, schedule):
    with pytest.raises(ValueError, match='masked'):
        _rod_run(engine, displacement_schedule=schedule)


@pytest.mark.parametrize('k',[10.,[10.],np.array([10.])])
def test_rod_equivalent_valid_unordered_controls(engine,k):
    r = _rod_run(engine,spring_k=k)
    np.testing.assert_allclose(r.edge_forces,[1.],rtol=1e-14)
    assert r.energy == pytest.approx(.05)
    np.testing.assert_allclose(r.positions_trajectory[-1][1],[1.1,0.,0.])


@pytest.mark.parametrize('k',[-1.,np.inf,np.nan,[-1.],[np.inf],[10.,10.]])
def test_invalid_stiffness(k):
    with pytest.raises(ValueError):
        _normalize_spring_stiffness(k,1)


@pytest.mark.parametrize('step, vector',[(np.inf,[0.,0.,0.]),(-1,[0.,0.,0.]),
                                         ([1],[0.,0.,0.]),(1,[0.,np.nan,0.]),(1,[0.,0.])])
def test_invalid_schedule(step, vector):
    with pytest.raises(ValueError):
        _prepare_displacement_schedule({1:[(step,vector)]},2,3)


def _force_out(engine, **kw):
    controls = dict(positions=np.array([[0.,0.,0.],[1.1,0.,0.],[2.2,0.,0.]]),
                    edges=np.array([[0,1]]), rest_lengths=np.array([1.]),
                    stiffness=np.array([10.]))
    controls.update(kw)
    return engine.compute_forces(**controls)


@pytest.mark.parametrize('arg,bad',[
    ('edges',[[0,1.9]]),('edges',[[0,-1]]),('edges',[[0,3]]),
    ('edges',[[0,2**32+1]]),('edges',[[0,np.nan]]),('edges',[0,1]),
    ('edges',np.ma.array([[0,1]], mask=[[False,True]])),
    ('positions',[[0.,0.,0.],[1.1,np.inf,0.]]),
    ('positions',np.ma.array([[0.,0.,0.],[1.1,0.,0.]],mask=True)),
    ('positions',[0.,1.]), ('rest_lengths',[0.]),('rest_lengths',[-1.]),
    ('rest_lengths',[np.inf]),('rest_lengths',[np.nan]),('rest_lengths',[1.,1.]),
    ('rest_lengths',np.ma.array([1.], mask=True)),('stiffness',[-1.]),
    ('stiffness',[np.inf]),('stiffness',[np.nan]),('stiffness',[10.,10.]),
    ('stiffness',np.ma.array([10.],mask=True)),
])
def test_raw_controls_rejected_before_cache_access(engine,arg,bad):
    keys = set(TaichiEngine._compute_forces_cache)
    with pytest.raises(ValueError):
        _force_out(engine, **{arg:bad})
    assert set(TaichiEngine._compute_forces_cache) == keys
    np.testing.assert_allclose(_force_out(engine),
                               [[1.,0.,0.],[-1.,0.,0.],[0.,0.,0.]],atol=1e-14)


def test_raw_integer_float_indices_valid(engine):
    np.testing.assert_array_equal(_force_out(engine,edges=[[0.,1.]]),_force_out(engine))
