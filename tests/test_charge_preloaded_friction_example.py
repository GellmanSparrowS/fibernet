import numpy as np
import pytest

from examples.charge_preloaded_friction import run_example


@pytest.mark.parametrize("subdivisions", [8, 16, 32])
def test_tangential_load_changes_normal_contact_and_friction(subdivisions):
    result = run_example(subdivisions)
    small = result["small_load"]
    opened = result["opening_load"]
    reversed_load = result["reversed_load"]
    control = result["frictionless_control"]
    assert small["state"] == "stick"
    assert small["traction_N"] > 1e-11
    assert abs(small["slip_work_J"]) < 1e-24
    assert opened["state"] == "open"
    assert opened["gap_m"] > 4e-9
    assert abs(opened["traction_N"]) < 1e-15
    assert reversed_load["state"] == "slide"
    assert reversed_load["traction_N"] > 2 * result["reference_friction_cap_N"]
    np.testing.assert_allclose(
        reversed_load["traction_N"], 0.3 * reversed_load["normal_reaction_N"], rtol=2e-8
    )
    assert reversed_load["slip_work_J"] > 1e-19
    assert control["state"] == "frictionless"
    assert abs(control["traction_N"]) < 1e-15
    assert abs(control["slip_work_J"]) < 1e-24
