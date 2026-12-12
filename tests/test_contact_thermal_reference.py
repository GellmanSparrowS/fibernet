import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfcx

from examples.contact_temperature_reference import run
from fibernet.sim._contact_thermal_reference import _constant_contact_response

ARGS = dict(left_temperature_K=353.15, right_temperature_K=299.15,
            left_effusivity=680., right_effusivity=1490.)


def test_perfect_contact_and_orientation():
    time = np.array([1e-7, 1e-6, 1e-5])
    x = _constant_contact_response(time, **ARGS)
    eL, eR = ARGS["left_effusivity"], ARGS["right_effusivity"]
    TL, TR = ARGS["left_temperature_K"], ARGS["right_temperature_K"]
    expected = (TL * eL + TR * eR) / (eL + eR)
    np.testing.assert_allclose(x.left_temperature_K, expected)
    np.testing.assert_allclose(x.right_temperature_K, expected)
    np.testing.assert_allclose(x.heat_flux_W_m2 * np.sqrt(time), (TL - expected) * eL / np.sqrt(np.pi))


def test_resistive_contact_with_independent_halfspace_convolution():
    # Solve the surface temperature integrals of the flux; substitution removes
    # the Abel singularity, and the assembly does not use the closed state.
    for r in (1e-7, 1e-5, 1e-3):
        eL, eR = ARGS["left_effusivity"], ARGS["right_effusivity"]
        TL, TR = ARGS["left_temperature_K"], ARGS["right_temperature_K"]
        for t in (5e-7, 50e-6, 1e-3):
            def flux(s):
                return (TL - TR) * erfcx((1 / eL + 1 / eR) * np.sqrt(s) / r) / r
            d = 2 * quad(lambda z: flux(max(0, t - z*z)), 0, np.sqrt(t), epsabs=1e-9)[0] / np.sqrt(np.pi)
            answer = _constant_contact_response(t, **ARGS, resistance_m2_K_W=r)
            np.testing.assert_allclose(answer[:2], (TL - d / eL, TR + d / eR), rtol=1e-11)
            np.testing.assert_allclose(answer.left_temperature_K - answer.right_temperature_K,
                                       r * answer.heat_flux_W_m2, atol=1e-11)


def test_swap_direction_continuity_and_limits():
    t = np.array([1e-5, 1e-4])
    rev = {("right_" + k[5:]) if k.startswith("left_") else ("left_" + k[6:]): v for k, v in ARGS.items()}
    x = _constant_contact_response(t, **ARGS, resistance_m2_K_W=1e-5)
    y = _constant_contact_response(t, **rev, resistance_m2_K_W=1e-5)
    np.testing.assert_allclose(x.left_temperature_K, y.right_temperature_K)
    np.testing.assert_allclose(x.heat_flux_W_m2, -y.heat_flux_W_m2)
    for r in (1e-24, 1e24):
        z = _constant_contact_response(t, **ARGS, resistance_m2_K_W=r)
        expected = _constant_contact_response(t, **ARGS)
        if r < 1:
            np.testing.assert_allclose(z, expected)
        else:
            np.testing.assert_allclose(z.left_temperature_K, ARGS["left_temperature_K"])
            np.testing.assert_allclose(z.right_temperature_K, ARGS["right_temperature_K"])


@pytest.mark.parametrize("t,overrides", [
    ([], {}), (0.0, {}), (np.nan, {}), (1e-4, {"left_effusivity": 0.0}),
    (1e-4, {"right_temperature_K": -1.0}), (1e-4, {"resistance_m2_K_W": -1.0}),
])
def test_invalid_inputs(t, overrides):
    with pytest.raises(ValueError):
        _constant_contact_response(t, **dict(ARGS, **overrides))


def test_example_separates_plate_and_fibre_response():
    out = run()["receivers"]
    assert out["glass"]["fibre_temperature_K"][-1] < out["polymer"]["fibre_temperature_K"][-1]
    assert out["glass"]["heat_flux_W_m2"][-1] > out["polymer"]["heat_flux_W_m2"][-1]


@pytest.mark.parametrize("temperature,effusivity,time,expected", [
    (1e-300, 1e300, 1e300, 2.820947917738781e-151),
    (1e300, 1e-300, 1e-300, 2.820947917738781e149),
])
def test_representable_flux_with_out_of_range_intermediates(temperature, effusivity, time, expected):
    for r in (0, 1e-200 if time > 1 else 1e-120):
        result = _constant_contact_response(
            time, left_temperature_K=temperature, right_temperature_K=0,
            left_effusivity=effusivity, right_effusivity=effusivity, resistance_m2_K_W=r,
        )
        np.testing.assert_allclose(result.heat_flux_W_m2, expected, rtol=3e-14, atol=0)


def test_unrepresentable_flux_is_rejected():
    for temperature, time, effusivity in ((1e300, 1e-300, 1e300), (1e-300, 1e300, 1e-300)):
        with pytest.raises(ValueError, match="floating-point"):
            _constant_contact_response(time, left_temperature_K=temperature,
                                       right_temperature_K=0, left_effusivity=effusivity,
                                       right_effusivity=effusivity)



def test_unrepresentable_weight_and_dimensionless_time_rejected():
    with pytest.raises(ValueError, match="floating-point"):
        _constant_contact_response(1, **dict(ARGS, left_effusivity=1e-300, right_effusivity=1e300))
    with pytest.raises(ValueError, match="floating-point"):
        _constant_contact_response(
            1e300, **dict(ARGS, left_effusivity=1e-300, right_effusivity=1e-300),
            resistance_m2_K_W=1e-200,
        )



@pytest.mark.parametrize("left_T,effusivity,time", [
    (1e300, 1.5e-323, 1.0),  # Normal true flux, subnormal combined effusivity.
    (1e-300, 1e-20, 1.0),  # Normal combined effusivity, subnormal true flux.
])
def test_subnormal_numerical_limits_are_explicit(left_T, effusivity, time):
    with pytest.raises(ValueError, match="floating-point"):
        _constant_contact_response(time, left_temperature_K=left_T,
                                   right_temperature_K=0.,
                                   left_effusivity=effusivity,
                                   right_effusivity=effusivity)
