import numpy as np

from examples.electrostatic_contact_feedback import run_example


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
