from importlib import import_module
from math import isclose

import pytest

from fibernet.examples import tet4_iterative_mechanoelectric_sweep as example


def test_existing_modes_cannot_be_combined_with_electrode_axes():
    with pytest.raises(SystemExit) as err:
        example.main(["--electrode-axes", "--initial-slope"])
    assert err.value.code == 2


def test_axial_and_transverse_response_at_same_grip_load():
    try:
        import_module("pyamg")
    except ImportError:
        pytest.skip("optional PyAMG backend is required")
    result = example.run_electrode_axes(refinement=1)
    assert result["mechanical_load_axis"] == "x"
    assert result["signed_grip_reaction_N"] == [-.5, .5]
    assert result["tetrahedra"] == 1056
    rows = result["electrodes_by_axis"]
    assert list(rows) == list("xyz")
    deltas = [row["relative_resistance_change"][1] for row in rows.values()]
    assert deltas[0] > 0. > deltas[1]
    assert isclose(deltas[1], deltas[2], rel_tol=2e-8)
    for row in rows.values():
        assert isclose(row["initial_log_resistance_derivative_per_N"],
                       row["central_log_resistance_slope_per_N"], abs_tol=1e-8)
        assert row["max_current_or_power_relative_error"] < 1e-7
