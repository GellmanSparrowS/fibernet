"""Independent statics admission and analytical checks (audit 008/009/037)."""
import numpy as np
import pytest

import fibernet as fn
from fibernet.sim.fem import BeamFrameFEM


@pytest.mark.parametrize("dim", [2, 3])
def test_default_folded_beam_matches_unit_load_flexibility(dim):
    length, modulus, radius = .01, 1e9, 3e-5
    area, inertia = np.pi * radius**2, np.pi * radius**4 / 4
    flexibility = (length**3/(modulus*inertia) *
                   np.array([[1/3, -.5], [-.5, 4/3]]) +
                   length/(modulus*area) * np.eye(2))
    delta = .001 * length
    truth = np.linalg.solve(flexibility, [delta, 0.])
    pos = np.array([[0., 0., 0.], [0., length, 0.],
                    [length, length, 0.]])[:, :dim]
    fem = BeamFrameFEM(E=modulus)
    solve = getattr(fem, f"solve_{dim}d")
    options = dict(fixed_nodes=[0], prescribed_disp={2: (delta,) + (0.,)*(dim-1)})
    args = np.array([[0, 1], [1, 2]]), pos, np.array([radius, radius])
    raw = solve(*args, **options)
    exact = solve(*args, damping=0., **options)
    np.testing.assert_array_equal(raw["u"], exact["u"])
    np.testing.assert_allclose(raw["reactions"][2, :2], truth, rtol=1e-6)
    np.testing.assert_allclose(raw["beam_energy"]["strain_energy"], .5*delta*truth[0], rtol=1e-6)
    np.testing.assert_allclose(raw["reactions"].sum(axis=0)[:dim], 0., atol=1e-14)
    ndof = 3 if dim == 2 else 6
    force = raw["reactions"][:, :dim]
    if dim == 2:
        moment = np.sum(pos[:, 0]*force[:, 1] - pos[:, 1]*force[:, 0] + raw["reactions"][:, 2])
    else:
        moment = (np.cross(pos, force) + raw["reactions"][:, 3:]).sum(axis=0)
    np.testing.assert_allclose(moment, 0., atol=1e-14)
    free = np.r_[np.arange(ndof, 2*ndof), np.arange(2*ndof+dim, 3*ndof)]
    np.testing.assert_allclose(raw["reactions"].ravel()[free], 0., atol=1e-14)
    assert raw["numerical_diagnostics"]["regularization"]["coefficient"] == 0.
    with pytest.warns(UserWarning, match="artificial diagonal"):
        perturbed = solve(*args, damping=1e-6, **options)
    assert perturbed["reactions"][2, 0] / truth[0] == pytest.approx(1.526969, rel=1e-6)
    with pytest.raises(ValueError, match="regularized research diagnostics"):
        fem.to_sim_result(perturbed)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("load", [0., 1e-6])
@pytest.mark.parametrize("damping", [0., 1e-6])
def test_floating_component_rejected_before_solve(dim, load, damping):
    pos = np.zeros((4, dim))
    pos[:, 0] = [0., .01, .02, .03]
    loads = np.zeros_like(pos)
    loads[-1, 0] = load
    with pytest.raises(ValueError, match="rigid-body"):
        getattr(BeamFrameFEM(), f"solve_{dim}d")(
            np.array([[0, 2], [1, 3]]), pos, np.array([3e-5, 3e-5]),
            forces=loads, fixed_nodes=[0], damping=damping)


@pytest.mark.parametrize("dim", [2, 3])
def test_partial_constraints_require_all_rigid_modes(dim):
    pos = np.zeros((2, dim)); pos[1, 0] = 1.
    solve = getattr(BeamFrameFEM(E=1e6), f"solve_{dim}d")
    args = np.array([[0], [1]]), pos, np.array([.01])
    with pytest.raises(ValueError, match="rigid-body"):
        solve(*args, prescribed_disp={0: (0.,)*dim})
    if dim == 2:
        result = solve(*args, prescribed_disp={0: (0., 0.), 1: (.001, 0.)})
        np.testing.assert_allclose(result["u"][1, :2], [.001, 0.])
    else:
        with pytest.raises(ValueError, match="rigid-body"):
            solve(*args, prescribed_disp={0: (0.,)*3, 1: (.001, 0., 0.)})
        result = solve(*args, prescribed_disp={0: (0.,)*4, 1: (.001, 0., 0.)})
        np.testing.assert_allclose(result["u"][1, :3], [.001, 0., 0.])


def test_unverified_path_gate_and_public_threshold():
    fem = BeamFrameFEM(E=1e6)
    for steps in (1, 5, 10):
        with pytest.raises(NotImplementedError, match="unverified"):
            fem.solve_2d_nonlinear(np.array([[0], [1]]), np.array([[0., 0.], [1., 0.]]),
                                   np.array([.01]), fixed_nodes=[0], prescribed_disp={},
                                   forces=np.array([[0., 0.], [1e-4, 0.]]), n_steps=steps)
    graph = fn.StructureGraph.from_numpy([[0, 0], [.5, 0], [1, 0]], [[0, 1], [1, 2]], [.005, .010])
    for ratio in (1.299999, 1.3):
        result = fn.simulate(graph, backend="fem", mode="stretch", stretch_ratio=ratio, E=1e6, nu=.3)
        force = result.edge_forces
        assert abs(force[0] - force[1]) / np.max(np.abs(force)) < 1e-7
    for options in ({"stretch_ratio": 1.31}, {"stretch_ratio": 1.01, "nonlinear": True}):
        with pytest.raises(NotImplementedError, match="linear"):
            fn.simulate(graph, backend="fem", mode="stretch", **options)
    with pytest.raises(ValueError, match="explicit"):
        fn.simulate(graph, backend="fem", mode="stretch")


def test_unverified_opt_in_stays_raw():
    fem = BeamFrameFEM(E=1e6)
    with pytest.warns(UserWarning, match="unverified"):
        raw = fem.solve_2d_nonlinear(
            np.array([[0], [1]]), np.array([[0., 0.], [1., 0.]]), np.array([.01]),
            prescribed_disp={1: (.001, 0.)}, fixed_nodes=[0],
            damping=0., n_steps=1, allow_unverified=True)
    assert raw["solver_status"]["equilibrium"] == "unverified"
    assert raw["reactions"] is None
    with pytest.raises(ValueError, match="cannot be converted"):
        fem.to_sim_result(raw)


@pytest.mark.parametrize("dim", [2, 3])
def test_missing_weak_lateral_load_rejected(dim, monkeypatch):
    import fibernet.ml.beam_frame_fem as module
    real_spsolve = module.spsolve
    def omit_weak_load(matrix, rhs):
        wrong = rhs.copy()
        wrong[1] = 0.
        return real_spsolve(matrix, wrong)
    monkeypatch.setattr(module, "spsolve", omit_weak_load)
    pos = np.zeros((2, dim)); pos[1, 0] = 1.
    loads = np.zeros_like(pos); loads[1, :2] = [1., 1e-10]
    with pytest.raises(ValueError, match="physical free-DOF equilibrium"):
        getattr(BeamFrameFEM(E=1e6), f"solve_{dim}d")(
            np.array([[0], [1]]), pos, np.array([.01]),
            fixed_nodes=[0], forces=loads)
