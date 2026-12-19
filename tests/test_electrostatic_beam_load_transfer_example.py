"""Independent contracts for the source-only consistent-load example."""

import numpy as np
import pytest

from examples.electrostatic_beam_load_transfer import _transfer, run_example


def test_uniform_transverse_load_recovers_consistent_end_moments():
    # Two-point Gauss integrates the cubic beam shape exactly.
    length = 1.7e-3
    axis = np.array([.8, .6, 0.])
    load_N_per_m = np.array([0., 0., -5.7e-7])
    t = (.5-.5/np.sqrt(3), .5+.5/np.sqrt(3))
    forces = np.tile(load_N_per_m*length/2, (2, 1))
    actual_f, actual_m, linear_f = _transfer(axis, length, t, forces)
    expected_m = np.cross(axis, load_N_per_m)*length**2/12
    np.testing.assert_allclose(actual_f, forces, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(linear_f, forces, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(actual_m, [expected_m, -expected_m], rtol=1e-12, atol=1e-27)


@pytest.mark.parametrize("kind", ["sheet", "dielectric_ground"])
def test_braced_frame_keeps_reactions_and_rotation_with_same_electric_field(kind):
    result = run_example(kind)
    assert result["joints"] == 24 and result["members"] == 75 and result["sampled_joints"] == 249
    tip = np.array(result["reference_distal_z_displacement_m"])
    assert np.all(np.isfinite(tip)) and np.max(np.abs(tip)) > 1e-10
    force_only, consistent = result["force_only"], result["force_and_moment"]
    for method in (force_only, consistent):
        # Both routes conserve the global resultant, not individual clamp reactions.
        assert method["force_error_N"] < 1e-20 and method["torque_error_Nm"] < 1e-23
    for key in ("translation", "rotation", "clamp_force", "clamp_moment"):
        assert consistent[f"{key}_relative_error"] < 2e-7
    assert force_only["translation_relative_error"] > .01
    assert force_only["rotation_relative_error"] > .5
    assert force_only["clamp_moment_relative_error"] > .5

