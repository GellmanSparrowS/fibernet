from unittest.mock import patch

import numpy as np

from examples.electrostatic_contact_feedback import _normal_reactions, run_example


def test_updated_electric_load_can_change_point_contact_status():
    coarse = run_example(8)
    fine = run_example(16)
    for result in (coarse, fine):
        case = result["near_threshold"]
        assert case["frozen"]["gap_m"][1] > 1e-8
        assert case["frozen"]["reaction_N"][1] == 0.0
        assert case["updated"]["gap_m"][1] < 1e-12
        assert 5e-10 < case["updated"]["reaction_N"][1] < 8e-10
        for name in ("above_threshold", "middle_charge_reversed", "uncharged"):
            control = result[name]["updated"]
            assert control["reaction_N"][1] == 0.0
            assert control["gap_m"][1] > 0.0
        np.testing.assert_array_equal(
            result["uncharged"]["updated"]["reaction_N"], [0.0, 0.0, 0.0]
        )
        assert case["force_residual_N"] < 3e-14
        assert case["moment_residual_Nm"] < 5.4e-18
    np.testing.assert_allclose(
        coarse["near_threshold"]["updated"]["reaction_N"][::2],
        fine["near_threshold"]["updated"]["reaction_N"][::2],
        rtol=0.01,
        atol=1e-12,
    )


def test_normal_contact_matches_manufactured_complementarity_states():
    rng = np.random.default_rng(413)
    for size in (3, 12, 64):
        basis = rng.normal(size=(size, size)) / np.sqrt(size)
        shape = np.eye(size) + basis @ basis.T
        expected = np.maximum(rng.normal(size=size), 0.0) * 1e-9
        separated = np.where(expected == 0.0, rng.uniform(size=size) * 1e-8, 0.0)
        for scale in (1e-16, 1.0, 1e16):
            compliance = shape * scale
            free_gap = separated * scale - compliance @ expected
            reaction = _normal_reactions(compliance, free_gap)
            np.testing.assert_allclose(reaction, expected, rtol=2e-12, atol=1e-21)


def test_exact_touch_with_zero_reaction_is_not_an_ambiguous_state():
    compliance = np.array([[2.0, 0.5], [0.5, 1.0]])
    np.testing.assert_array_equal(
        _normal_reactions(compliance, np.array([0.0, 1e-9])), [0.0, 0.0]
    )
    # Stop 1 carries the load. Stop 2's resulting gap is exactly zero
    # even though its reaction stays zero.
    np.testing.assert_allclose(
        _normal_reactions(compliance, np.array([-2e-9, -0.5e-9])),
        [1e-9, 0.0],
        rtol=1e-14,
        atol=1e-23,
    )


def test_unresolved_weak_stop_is_not_hidden_by_another_stop():
    # Deliberately emulate an NNLS backend that drops a weak row. Its
    # penetration would be masked by scaling the certificate by the other row.
    with patch("examples.electrostatic_contact_feedback.nnls", return_value=(np.array([0.0, 1.0]), 0.0)):
        with np.testing.assert_raises_regex(RuntimeError, "balance did not close"):
            _normal_reactions(np.diag([1e-12, 1.0]), np.array([-1e-20, -1.0]))
