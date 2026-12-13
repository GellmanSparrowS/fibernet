import numpy as np

from examples.charge_conditioned_pull_off import _fixture, run_example


def test_charge_and_temperature_are_separate_controls():
    coarse = run_example(segments=6, steps=240)
    fine = run_example(segments=12, steps=480)
    for run in (coarse, fine):
        for label, result in run.items():
            fraction = result["formed_fraction"]
            work = result["fracture_fJ"]
            assert abs(result["thermal_balance_error_nJ"]) < 1e-8
            assert abs(result["pull_work_error_fJ"]) < 5e-6
            assert 0. < fraction["fiber_collector"] < 1.
            if label.endswith("cool"):
                assert fraction["fiber_fiber"] == work["fiber_fiber"] == 0.
                assert result["failure_order"] == ["fiber_collector"]
            else:
                assert 0. < fraction["fiber_fiber"] < 1.
                assert result["failure_order"] == ["fiber_collector", "fiber_fiber"]
            # The available full-junction work is 1/2 * peak * failure gap.
            np.testing.assert_allclose(
                list(work.values()), [.03135 * fraction["fiber_collector"],
                                      .0806 * fraction["fiber_fiber"]],
                rtol=1e-12, atol=1e-13,
            )
        assert (run["charged_warm"]["conditioning_normal_force_nN"]["fiber_collector"] >
                run["neutral_warm"]["conditioning_normal_force_nN"]["fiber_collector"])
        assert (run["charged_warm"]["peak_nN"]["fiber_collector"] >
                run["neutral_warm"]["peak_nN"]["fiber_collector"])

    for label in coarse:
        for port in ("fiber_collector", "fiber_fiber"):
            np.testing.assert_allclose(
                coarse[label]["formed_fraction"][port], fine[label]["formed_fraction"][port],
                rtol=.01, atol=1e-6,
            )


def test_generalized_reactions_are_not_just_total_board_charge():
    compliance, displacement = _fixture(12)
    assert np.all(np.linalg.eigvalsh(compliance) > 0.)
    assert compliance[0, 1] < 0.
    increment = -np.linalg.solve(compliance, displacement)
    assert increment[0] > 4 * increment[1] > 0.
