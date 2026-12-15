# SPDX-License-Identifier: MIT
from functools import lru_cache

import pytest

from examples.charged_fiber_first_touch import run_example


@lru_cache(None)
def _baseline():
    return run_example(segment_count=2)


def test_charge_sign_changes_resolved_contact_but_neutral_does_not_choose_a_path():
    case = _baseline()
    assert case["opposite"]["classification"] == "fiber"
    assert case["same"]["classification"] == "plate"
    assert case["opposite"]["higher_touch_um"] > case["same"]["higher_touch_um"]
    assert abs(case["uncharged"]["fiber_gap_at_plate_nm"]) <= 5
    assert case["uncharged"]["thermal"] is None


def test_only_the_resolved_contact_conducts_and_the_thermal_state_is_retained():
    case = _baseline()
    for label, hot_link, absent_link in (
        ("opposite", "incoming_to_fiber_J", "incoming_to_collector_J"),
        ("same", "incoming_to_collector_J", "incoming_to_fiber_J"),
    ):
        dwell, opened = case[label]["thermal"]
        assert dwell[hot_link] > 1e-10
        assert dwell[absent_link] == opened[hot_link] == opened[absent_link] == 0
        assert abs(opened["receiver_to_collector_J"]) > 1e-12
        assert max(dwell["error_K"], opened["error_K"]) < 0.010
        assert max(abs(dwell["energy_defect_J"]), abs(opened["energy_defect_J"])) < 1e-19


def test_reference_options_are_bounded():
    with pytest.raises(TypeError):
        run_example(segment_count=2.0)
    with pytest.raises(TypeError):
        run_example(mirror=True)
    with pytest.raises(ValueError):
        run_example(thermal_steps=1)
