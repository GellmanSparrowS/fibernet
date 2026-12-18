import numpy as np
from scipy.linalg import expm

from examples.charge_contact_overlap import (
    _HEIGHTS, _INITIAL_CHARGE_C, _INV_CAPACITANCE, _replay, compare_contact_overlap,
)


def test_overlapping_contacts_at_the_same_final_pose():
    result = compare_contact_overlap()
    rate = np.log(2.)
    bridge = np.array([[-.5, .5], [.5, -.5]]) * rate
    plate = np.diag([-rate, 0.])
    simultaneous = expm((bridge + plate) / 2.)
    forward = expm(plate / 2.) @ simultaneous @ expm(bridge / 2.)
    oracle = (forward, forward.T)
    for out, propagator in zip(result.values(), oracle):
        q = np.asarray(out["charge_C"]) / _INITIAL_CHARGE_C
        np.testing.assert_allclose(q, propagator[:, 1], rtol=0., atol=3e-15)
        expected_heat = (1. - q @ q) / 2 * _INV_CAPACITANCE * _INITIAL_CHARGE_C**2
        np.testing.assert_allclose(out["joule_heat_J"], expected_heat, rtol=2e-14)
        overlap = [i for i in out["intervals"] if i["bridge_touch"] and i["plate_touch"]]
        assert [(i["start_s"], i["end_s"]) for i in overlap] == [(.75, 1.25)]
    a, b = result.values()
    assert abs(a["charge_C"][1] - b["charge_C"][1]) < 1e-27
    assert a["ground_leakage_C"] - b["ground_leakage_C"] > .09 * _INITIAL_CHARGE_C
    assert abs(a["fiber_force_N"][1][2] - b["fiber_force_N"][1][2]) > 8e-8


def test_finite_tip_and_insulating_controls_do_not_transfer_charge():
    outside = _replay(_HEIGHTS, offset_radii=8.)
    insulated = _replay(_HEIGHTS, conductive=False)
    assert not any(i["bridge_touch"] for i in outside["intervals"])
    assert any(i["bridge_touch"] and i["plate_touch"] for i in insulated["intervals"])
    for out in (outside, insulated):
        assert out["charge_C"] == [0., _INITIAL_CHARGE_C]
        assert out["joule_heat_J"] == out["ground_leakage_C"] == 0.


def test_scaling_conductance_and_capacitance_is_not_identifiable_from_force():
    a = _replay(_HEIGHTS)
    b = _replay(_HEIGHTS, circuit_scale=2.)
    for x, y in zip(a["intervals"], b["intervals"]):
        np.testing.assert_allclose(x["charge_C"], y["charge_C"], rtol=2e-14, atol=1e-28)
    np.testing.assert_allclose(a["fiber_force_N"], b["fiber_force_N"], rtol=2e-14, atol=1e-20)
    np.testing.assert_allclose(a["joule_heat_J"], 2. * b["joule_heat_J"], rtol=2e-14)
