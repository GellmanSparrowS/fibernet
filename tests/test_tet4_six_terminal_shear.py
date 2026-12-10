"""Test the six-pad shear example without an iterative dependency."""
from examples.tet4_six_terminal_shear import run


def test_additional_current_drive_increases_weakest_shear_signal():
    result = run(1)
    three, four = result["comparison"]
    assert (result["pads"], three["drive_count"], four["drive_count"]) == (6, 3, 4)
    assert result["reciprocity_error"] < 1e-9
    weak_three = three["shear_singular_values_microvolt"][-1]
    weak_four = four["shear_singular_values_microvolt"][-1]
    assert .05 < weak_three < .1
    assert 4*weak_three < weak_four < .45
    assert four["mixed_shear_residual_microvolt"] > 2*three["mixed_shear_residual_microvolt"]
    assert max(x["no_shear_control_microvolt"] for x in (three, four)) < 1e-5
