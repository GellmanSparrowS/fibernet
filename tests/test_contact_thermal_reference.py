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


def test_finite_contact_two_cell_history_has_exact_flux_and_energy():
    from examples.contact_temperature_reference import _finite_contact_history

    left = (2e-6, 0.2, 2e6, 1)
    right = (3e-6, 0.6, 2e6, 1)
    resistance = 2e-6
    conductance = 1 / (left[0] / (2 * left[1]) + resistance + right[0] / (2 * right[1]))
    c_left, c_right = left[0] * left[2], right[0] * right[2]
    stages = [(3e-6, True), (9e-6, False), (8e-6, True)]
    history = _finite_contact_history(left, right, stages, left_K=350., right_K=300.,
                                      resistance=resistance)
    prior = 0.0
    clock = 0.0
    for row, (duration, touching) in zip(history, stages):
        clock += duration if touching else 0.0
        differential = 50. * np.exp(-clock * conductance * (1 / c_left + 1 / c_right))
        flux = conductance * differential if touching else 0.0
        transfer = (50. - differential) / (1 / c_left + 1 / c_right)
        assert row["stage_heat_J_m2"] == pytest.approx(transfer - prior, abs=1e-10)
        assert row["heat_flux_W_m2"] == pytest.approx(flux)
        assert row["fibre_mean_temperature_K"] == pytest.approx(350. - transfer / c_left)
        assert row["receiver_mean_temperature_K"] == pytest.approx(300. + transfer / c_right)
        if touching:
            assert row["fibre_temperature_K"] - row["receiver_temperature_K"] == pytest.approx(
                resistance * flux,
            )
        prior = transfer


def test_finite_contact_matches_early_halfspace_and_reverses_heat():
    from examples.contact_temperature_reference import _finite_contact_history

    left = (10e-6, 0.21, 2.2e6, 128)
    right = (60e-6, 1.2, 2230 * 830., 240)
    resistance = 1e-5
    conditions = dict(left_K=353.15, right_K=299.15, resistance=resistance)
    answer, = _finite_contact_history(left, right, [(5e-6, True)], **conditions)
    reversed_answer, = _finite_contact_history(right, left, [(5e-6, True)], left_K=299.15,
                                               right_K=353.15, resistance=resistance)
    reference = _constant_contact_response(
        5e-6, left_temperature_K=conditions["left_K"],
        right_temperature_K=conditions["right_K"],
        left_effusivity=np.sqrt(left[1] * left[2]),
        right_effusivity=np.sqrt(right[1] * right[2]),
        resistance_m2_K_W=resistance,
    )
    assert answer["heat_flux_W_m2"] == pytest.approx(reference.heat_flux_W_m2, rel=0.005)
    assert answer["fibre_temperature_K"] == pytest.approx(reference.left_temperature_K, abs=0.2)
    assert answer["receiver_temperature_K"] == pytest.approx(reference.right_temperature_K, abs=0.2)
    assert answer["stage_heat_J_m2"] == pytest.approx(-reversed_answer["stage_heat_J_m2"], abs=1e-8)
    assert answer["fibre_temperature_K"] == pytest.approx(reversed_answer["receiver_temperature_K"])


def test_recontact_example_keeps_internal_heat_profiles():
    from examples.contact_temperature_reference import _run_history

    for histories in _run_history()["receivers"].values():
        coupled = histories["continuous"]
        interrupted = histories["interrupted"]
        assert coupled[-1]["elapsed_s"] == pytest.approx(interrupted[-1]["elapsed_s"])
        for before, after in ((coupled[0], coupled[1]), (interrupted[0], interrupted[1])):
            assert after["heat_flux_W_m2"] == after["stage_heat_J_m2"] == 0.0
            assert after["fibre_mean_temperature_K"] == pytest.approx(before["fibre_mean_temperature_K"])
            assert after["receiver_mean_temperature_K"] == pytest.approx(before["receiver_mean_temperature_K"])
            assert after["fibre_temperature_K"] > before["fibre_temperature_K"]
        assert interrupted[-1]["cumulative_heat_J_m2"] > coupled[-1]["cumulative_heat_J_m2"]
