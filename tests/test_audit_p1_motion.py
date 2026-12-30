"""Regression tests for invalid stretch, numerical damping and callback safety."""
import numpy as np
import pytest
import fibernet as fn
from fibernet.sim.accelerated import TaichiEngine, _prepare_displacement_schedule


def chain(dim=3, vertical=False):
    g = fn.StructureGraph(dim, tolerance=1e-12)
    for i in range(3):
        p = [0., float(i), 0.] if vertical else [float(i), 0., 0.]
        g.add_node(p[:dim])
    for i in range(2):
        g.add_edge(i, i+1, radius=.01)
    return g


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("backend", ["fem", "spring"])
def test_nonunit_zero_span(dim, backend):
    if backend == "spring":
        pytest.importorskip("taichi")
    kwargs = dict(nonlinear=False) if backend == "fem" else dict(num_steps=10, num_threads=1)
    for ratio in [1.01, .99]:
        with pytest.raises(ValueError, match="nonzero x span"):
            fn.simulate(chain(dim, True), backend=backend, stretch_ratio=ratio, **kwargs)
    if backend == "fem":
        # Unit ratio does not define opposing physical x grips on a vertical
        # member. Keep the neutral-state oracle through explicit raw supports.
        g = chain(dim, True)
        with pytest.raises(ValueError, match="split tied"):
            fn.simulate(g, backend=backend, stretch_ratio=1., **kwargs)
        from fibernet.sim.fem import BeamFrameFEM
        p,e,radii = g.to_numpy()
        solve = getattr(BeamFrameFEM(), f"solve_{dim}d")
        raw = solve(e.T, p[:, :dim], radii, forces=np.zeros((len(p),dim)),
                    fixed_nodes=[0])
        np.testing.assert_array_equal(raw["u"],0.)
        np.testing.assert_array_equal(raw["reactions"],0.)
    else:
        r = fn.simulate(chain(dim, True), backend=backend, stretch_ratio=1., **kwargs)
        assert r.max_displacement == pytest.approx(0.)


@pytest.mark.parametrize("ratio", [0., -.01, np.nan, np.inf, True])
def test_legacy_ratio_validation(ratio):
    with pytest.raises(ValueError, match="finite positive"):
        fn.simulate(chain(), backend="fem", strain=ratio, nonlinear=False)


@pytest.mark.parametrize("dim", [2, 3])
def test_raw_fem_ratio(dim):
    from fibernet.sim.fem import BeamFrameFEM
    with pytest.raises(ValueError, match="finite positive"):
        BeamFrameFEM().stretch_test(chain(dim), target_stretch=-.01, dim=dim, nonlinear=False)


def test_observer_reentry_and_recovery():
    pytest.importorskip("taichi")
    g = chain()
    kw = dict(mode="dynamics", backend="spring", num_threads=1, num_steps=6, dt=.01,
              spring_k=100., dashpot=0., fixed_nodes=[0], save_interval=1,
              external_force=np.array([[0.,0.,0.],[2.,0.,0.],[2.,0.,0.]]))
    ref = fn.simulate(g, **kw)
    def watch(event):
        if event.step == 6:
            fn.simulate(g, **kw)
    with pytest.raises(RuntimeError, match="recursively"):
        fn.simulate(g, state_observer=watch, **kw)
    marker = RuntimeError("observer sentinel")
    def fail(event):
        raise marker
    with pytest.raises(RuntimeError) as e:
        fn.simulate(g, state_observer=fail, **kw)
    assert e.value is marker
    actual = fn.simulate(g, **kw)
    np.testing.assert_array_equal(ref.displacements, actual.displacements)
    np.testing.assert_array_equal(ref.edge_forces, actual.edge_forces)


@pytest.mark.parametrize("steps", [200, 800])
def test_moving_grip_numeric_dashpot_boundary(steps):
    pytest.importorskip("taichi")
    dt = .5/steps
    path = [(i,[.2*dt**2*i*(i+1),0.,0.]) for i in range(steps+1)]
    base = dict(mode="dynamics", backend="spring", num_threads=1, drag=0., dt=dt,
                num_steps=steps, stiffness=50., external_force=np.tile([.4,0.,0.],(3,1)))
    zero = fn.simulate(chain(), dashpot=0., displacement_schedule={0:path,2:path}, **base)
    free = fn.simulate(chain(), dashpot=10., **base)
    locked = fn.simulate(chain(), dashpot=10., displacement_schedule={0:path,2:path}, **base)
    assert np.max(np.abs(zero.edge_forces)) < 1e-9
    assert np.max(np.abs(free.edge_forces)) < 1e-9
    assert np.max(np.abs(locked.edge_forces)) > 1.


def test_sorted_schedule_matches_legacy_interpolation():
    rows = [(7.5,[1.,2.,3.]),(.5,[0.,0.,0.]),(2.5,[3.,1.,2.])]
    prepared = _prepare_displacement_schedule({2:rows},3,3)[2]
    for step in np.linspace(0, 9, 71):
        np.testing.assert_array_equal(
            TaichiEngine._interpolate_schedule(prepared, step, 10),
            TaichiEngine._interpolate_schedule(rows, step, 10))
