# SPDX-License-Identifier: MIT
"""First-order geometry-only resistance slope versus signed oblique re-solves."""
import json

import numpy as np

from examples import tet4_directional_resistance as demo


def test_directional_response_on_two_equal_volume_layouts(capsys):
    demo.main()
    output = json.loads(capsys.readouterr().out)
    assert (output["nodes"], output["tetrahedra"]) == (387, 1056)
    baseline = output["unloaded_resistance_ohm"]
    assert 3500 < baseline < 3800
    direction = np.asarray(output["held_out_force_direction_xyz"])
    np.testing.assert_allclose(direction, np.array([2., -1., 2.]) / 3)
    assert set(output["layouts"]) == {"near", "far"}
    near, far = [output["layouts"][name] for name in ("near", "far")]
    for layout in (near, far):
        assert layout["stiff_cell_count"] == 528
        np.testing.assert_allclose(layout["stiff_volume_m3"], 1.375e-9, rtol=1e-12)
        assert 1e-3 < layout["peak_strain_tensor_norm"] < .005
        g = np.asarray(layout["log_R_gradient_per_N"])
        assert g[0] > 5 * g[1] > 5e-4
        np.testing.assert_allclose(g[1], g[2], rtol=5e-9)
        predicted = layout["predicted_log_R_slope_per_N"]
        np.testing.assert_allclose(predicted, g @ direction, rtol=1e-12)
        samples = layout["held_out_samples"]
        assert [sample["force_magnitude_N"] for sample in samples] == [.30, .15, .075]
        errors = []
        for sample in samples:
            plus, minus = sample["resistance_plus_ohm"], sample["resistance_minus_ohm"]
            assert minus < baseline < plus
            observed = np.log(plus / minus) / (2 * sample["force_magnitude_N"])
            np.testing.assert_allclose(observed, predicted, rtol=3e-5)
            np.testing.assert_allclose(observed, sample["centered_log_R_slope_per_N"],
                                       atol=3e-14, rtol=0)
            errors.append(abs(observed - predicted))
        assert errors[0] > 3 * errors[1] > 9 * errors[2]
    # The response remains anisotropic and placement-dependent; this range is
    # for this synthetic case, not a constitutive property of either material.
    ratio = near["predicted_log_R_slope_per_N"] / far["predicted_log_R_slope_per_N"]
    assert 1.02 < ratio < 1.04


def test_constant_traction_uses_the_same_physical_cap(capsys):
    demo.main(["--traction"])
    fixed_traction = json.loads(capsys.readouterr().out)
    assert fixed_traction["loading"] == "constant_cartesian_traction"
    assert fixed_traction["refinement"] == 1
    np.testing.assert_allclose(fixed_traction["loaded_cap_area_m2"], .75e-6, rtol=1e-13)
    for layout in fixed_traction["layouts"].values():
        np.testing.assert_allclose(layout["stiff_volume_m3"], 1.375e-9, rtol=1e-12)
        assert all(s["resistance_minus_ohm"] < fixed_traction["unloaded_resistance_ohm"] <
                   s["resistance_plus_ohm"] for s in layout["held_out_samples"])
        assert abs(layout["held_out_samples"][-1]["slope_error_per_N"]) < 1e-8


def test_refinement_requires_fixed_traction(capsys):
    import pytest

    with pytest.raises(SystemExit) as error:
        demo.main(["--refinement", "2"])
    assert error.value.code == 2
    assert "requires --traction" in capsys.readouterr().err
