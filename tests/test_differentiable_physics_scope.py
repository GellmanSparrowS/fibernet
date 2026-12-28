"""Physical boundary controls for the differentiable linear beam API."""

import math

import pytest

torch = pytest.importorskip("torch")
from fibernet.ml import DifferentiableFEA, PhysicsOptimizer


@pytest.fixture
def cantilever():
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        length, radius, modulus = .01, .0001, 1e9
        inertia = math.pi * radius**4 / 4
        pos = torch.tensor([[0., 0.], [length, 0.]])
        edges = torch.tensor([[0], [1]])
        radii = torch.tensor([radius], requires_grad=True)
        fixed = torch.tensor([0])
        fea = DifferentiableFEA(youngs_modulus=modulus, element_type="beam")
        fea.solver.damping = 0.
        yield fea, edges, pos, radii, fixed, length, radius, modulus, inertia
    finally:
        torch.set_default_dtype(old_dtype)


def test_transverse_cantilever_axial_measure_excludes_bending(cantilever):
    fea, edges, pos, radii, fixed, L, r, E, I = cantilever
    P = 2.35619e-6
    result = fea(edges, pos, radii, torch.tensor([[0., 0.], [0., P]]), fixed)
    u = result["displacements"]
    assert u[1, 1].item() == pytest.approx(P*L**3/(3*E*I), rel=1e-7)
    assert u[1, 2].item() == pytest.approx(P*L**2/(2*E*I), rel=1e-7)
    assert result["stresses"].item() == 0.
    assert result["max_stress"] is result["max_abs_axial_stress"]
    assert result["max_abs_axial_stress"].item() == 0.
    assert P*L*r/I == pytest.approx(30_000., rel=1e-5)


@pytest.mark.parametrize("theta", [.01, math.pi/2])
def test_end_moment_retains_initial_configuration_linear_response(cantilever, theta):
    fea, edges, pos, radii, fixed, L, r, E, I = cantilever
    M = theta*E*I/L
    result = fea(edges, pos, radii, torch.tensor([[0., 0., 0.], [0., 0., M]]), fixed)
    u = result["displacements"][1]
    x, y = 1 + u[0].item()/L, u[1].item()/L
    assert u[2].item() == pytest.approx(theta, rel=1e-7)
    assert (x, y) == pytest.approx((1, theta/2), rel=1e-7)
    finite_x, finite_y = math.sin(theta)/theta, (1-math.cos(theta))/theta
    if theta < .1:
        assert abs(x-finite_x) < 2e-5
        assert abs(y-finite_y) < 1e-7
    else:
        assert abs(x-finite_x) > .36
        assert abs(y-finite_y) > .14


def test_axial_stress_sign_and_legacy_alias_gradient(cantilever):
    fea, edges, pos, radii, fixed, L, r, E, I = cantilever
    load = -1e-3
    for element in ("spring", "beam"):
        model = DifferentiableFEA(youngs_modulus=E, element_type=element)
        model.solver.damping = 0.
        result = model(edges, pos, radii, torch.tensor([[0., 0.], [load, 0.]]), fixed)
        assert result["stresses"].item() == pytest.approx(load/(math.pi*r*r))
        assert result["max_stress"] is result["max_abs_axial_stress"]
        result["max_abs_axial_stress"].backward()
        assert radii.grad.item() < 0
        radii.grad.zero_()


def test_historical_stress_objective_has_axial_meaning(cantilever):
    fea, edges, pos, radii, fixed, L, r, E, I = cantilever
    load = -1e-3
    forces = torch.tensor([[0., 0.], [load, 0.]])
    expected = fea(edges, pos, radii, forces, fixed)["max_abs_axial_stress"].item()
    result = PhysicsOptimizer(fea, lr=1e-6).optimize(
        edges, pos, radii.detach(), forces, fixed, n_iterations=1,
        min_radius=r/2, max_radius=2*r, objective="stress", verbose=False,
    )
    assert result["history"]["objective"] == [expected]
    assert result["history"]["max_stress"] == [expected]
    assert result["final_result"]["max_stress"] is result["final_result"]["max_abs_axial_stress"]
