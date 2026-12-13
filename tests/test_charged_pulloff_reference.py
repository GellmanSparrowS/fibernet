import numpy as np
import pytest
from scipy.integrate import simpson

from examples.charged_pulloff_reference import run


@pytest.fixture(scope="module")
def cases():
    return run()["cases"]


def test_energy_terms_and_uncharged_control(cases):
    for key, case in cases.items():
        assert abs(case["work_residual_J"]) < 4e-17
        if key.startswith("uncharged"):
            assert case["electrostatic_energy_change_J"] == 0.
        else:
            assert case["electrostatic_energy_change_J"] > 5e-15
        if key.endswith("/no_cohesion"):
            assert case["cohesive_work_J"] == 0.
        else:
            assert case["cohesive_work_J"] == pytest.approx(2.8e-14, rel=1e-9)


def test_actuator_is_not_the_local_opening(cases):
    for electrical in ("uncharged", "net_neutral"):
        dry = cases[f"{electrical}/no_cohesion"]
        bonded = cases[f"{electrical}/cohesive"]
        x = np.asarray(bonded["actuator_position_m"])
        d = np.asarray(bonded["local_opening_m"])
        assert np.all(np.diff(x) > 0.) and np.all(np.diff(d) > 0.)
        assert np.max(np.abs((x - x[0]) - d)) > 5e-9
        np.testing.assert_allclose(bonded["actuator_work_J"] - dry["actuator_work_J"],
                                   bonded["cohesive_work_J"], rtol=2e-3, atol=1e-19)
        # Recompute each segment without integrating across the two kinks.
        boundaries = (0, int(np.searchsorted(d, 0.24e-6)),
                      int(np.searchsorted(d, 1.2e-6)), len(d) - 1)
        f = np.asarray(bonded["actuator_force_N"])
        external = sum(simpson(f[i:j+1], x=x[i:j+1])
                       for i, j in zip(boundaries, boundaries[1:]))
        expected = (bonded["elastic_energy_change_J"] +
                    bonded["electrostatic_energy_change_J"] + bonded["cohesive_work_J"])
        assert external == pytest.approx(expected, abs=4e-17)
