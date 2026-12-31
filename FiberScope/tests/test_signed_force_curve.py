"""Physical signed reaction and lossless cache roundtrip, not a plot envelope."""
from pathlib import Path
import sys

import numpy as np
import pytest

# Import this exact checkout's lightweight app/solver, never a cached product.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fslab import simcache
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.reduced_beam import Engine2


class BarFactory:
    def __init__(self, chain=False):
        self.chain = chain

    def key(self):
        return ('signed-reaction-fixture', self.chain)

    def build(self):
        graph = StructureGraph(2)
        points = ((0.,0.), (.5,0.), (1.,0.)) if self.chain else ((0.,0.), (1.,0.))
        for point in points:
            graph.add_node(point)
        for i in range(len(points) - 1):
            graph.add_edge(i, i+1, radius=.05)
        return graph


def _check_fresh_cached(factory, cfg, tmp_path, monkeypatch):
    graph = factory.build()
    raw = Engine2(graph, cfg.engine_cfg(graph.num_nodes)).run()
    fresh = simcache.run_stretch(factory, cfg, cache_dir=str(tmp_path), use_cache=False)
    assert not fresh.cache_hit
    np.testing.assert_array_equal(fresh.force_curve, raw.force_curve)
    np.testing.assert_array_equal(fresh.strain_levels, raw.strain_levels)
    np.testing.assert_array_equal(fresh.frames_xy, raw.frames_xy)
    for channel, values in raw.energies.items():
        np.testing.assert_array_equal(fresh.energies[channel], values)
    # A second request with the same graph/control must actually read its
    # saved cache, not pass by rerunning a deterministic solver.
    with monkeypatch.context() as m:
        def unexpected(*args, **kwargs):
            pytest.fail("cache hit unexpectedly recomputed the solver")
        m.setattr(simcache.Engine2, 'run', unexpected)
        cached = simcache.run_stretch(factory, cfg, cache_dir=str(tmp_path))
    assert cached.cache_hit and cached.cache_key == fresh.cache_key
    np.testing.assert_array_equal(cached.force_curve, raw.force_curve)
    np.testing.assert_array_equal(cached.strain_levels, raw.strain_levels)
    for channel, values in raw.energies.items():
        np.testing.assert_array_equal(cached.energies[channel], values)
    return raw


@pytest.mark.parametrize('ratio', [.9,1.1])
def test_single_bar_signed_force_and_work(ratio, tmp_path, monkeypatch):
    factory = BarFactory()
    cfg = simcache.RunConfig(target_stretch=ratio, stiffness=100.,
        use_bending=False, use_contact=False, auto_scale=False,
        num_steps=4, save_interval=1, ramp_fraction=1., n_increments=0)
    raw = _check_fresh_cached(factory, cfg, tmp_path, monkeypatch)
    # Unit bar with k=100 uses F = k*(stretch-1); signed force and
    # incremental grip work must remain mutually consistent.
    truth = 100. * (raw.strain_levels - 1.)
    np.testing.assert_allclose(raw.force_curve, truth, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.force_curve[-1], 100.*(ratio-1.), rtol=1e-7)
    np.testing.assert_allclose(raw.energies['work'][-1], .5*100.*(ratio-1.)**2,
                               rtol=1e-7)


def test_dynamic_tension_can_relax_without_fracture(tmp_path, monkeypatch):
    # A three-node axial chain with a free center node and no dissipative
    # drag has real signed reaction variation during the held grip phase.
    # This is a resolved dynamic trajectory, not a static stiffness claim.
    factory = BarFactory(chain=True)
    cfg = simcache.RunConfig(target_stretch=1.1, stiffness=10000.,
        use_bending=False, use_contact=False, auto_scale=False,
        num_steps=2000, save_interval=100, ramp_fraction=.2,
        n_increments=0, drag=0.)
    raw = _check_fresh_cached(factory, cfg, tmp_path, monkeypatch)
    assert np.min(np.diff(raw.force_curve)) < -100.
    assert raw.force_curve[-1] < .2*raw.force_curve.max()
    assert raw.n_edges == 2
