"""Synthetic regressions for prescribed friction-history load landmarks."""
import numpy as np

from examples.interrupted_fiber_friction import _replay, run_example


def test_short_unloading_resets_old_traction_even_with_closed_endpoints():
    out = run_example()
    miss, resolve, reference = [out[k] for k in ("coarse", "aligned", "fine")]
    assert miss["minimum_sampled_normal_fraction"] == 1.
    assert resolve["minimum_sampled_normal_fraction"] == 0.
    assert reference["minimum_sampled_normal_fraction"] == 0.
    assert np.linalg.norm(miss["final_contact_traction"]) > 1e-3
    for result in (resolve, reference):
        np.testing.assert_allclose(result["final_contact_traction"], 0., atol=2e-11, rtol=0.)
        assert result["tangential_loss"] > 1e-6
    np.testing.assert_allclose(resolve["tangential_loss"], reference["tangential_loss"], atol=1e-11, rtol=1e-7)
    for result in out.values():
        assert abs(result["discrete_work_identity_residual"]) < 2e-13


def test_unloading_releases_exact_elastic_energy_but_open_transport_does_no_work():
    # A diagonal compliance decouples the two synthetic contacts. A is
    # initially loaded; while it unloads the drive is fixed, so the initial
    # spring energy equals friction work. Transport during zero capacity and
    # reload at the unstressed reference then add no friction work.
    op = 2. * np.eye(4)
    caps = np.ones(2)
    knots = (.09375, .15625, .21875, .28125)
    out = _replay(op, caps, knots, [0., *knots, 1.])
    np.testing.assert_allclose(out["tangential_loss"], .35**2 + .22**2, rtol=0., atol=2e-12)
    np.testing.assert_allclose(out["final_contact_traction"], 0., rtol=0., atol=2e-12)
