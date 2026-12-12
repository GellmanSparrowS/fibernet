from examples.fixed_charge_beam_snapshot import run_example


def test_fixed_charge_beam_snapshot_has_independent_sign_controls():
    result = run_example()
    assert result["nodes"] == 27 and result["edges"] == 26
    assert result["mechanical_components"] == 1
    assert result["same_sign_outer_y_N"] < -1e-10
    assert result["opposite_middle_outer_y_N"] > 1e-10
    assert result["collector_force_on_network_z_N"] < -1e-10
    assert result["neutral_force_norm_N"] == 0.0
    assert result["pair_sheet_force_balance_N"] < 1e-21
    assert 1e-9 < result["max_linear_displacement_m"] < 1e-6
    assert result["min_linear_height_m"] > 30e-6
