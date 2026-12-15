import json
import subprocess
import sys
import unittest

import numpy as np


class TestFirstContactHeatPaths(unittest.TestCase):
    def test_source_example(self):
        raw = subprocess.check_output(
            [sys.executable, "-m", "examples.first_contact_heat_paths"],
            text=True, timeout=45,
        )
        fiber, plate = json.loads(raw)
        assert [c["first_contact"] for c in (fiber, plate)] == ["fiber", "collector"]
        np.testing.assert_allclose(
            [c["first_height_um"] for c in (fiber, plate)], [13.840572873934304, 10.]
        )
        assert fiber["fiber_gap_at_collector_height_um"] > 0.33
        for case in (fiber, plate):
            dwell, separated = case["stages"]
            assert separated["incoming_to_fiber_J"] == separated["incoming_to_collector_J"] == 0
            for stage in case["stages"]:
                np.testing.assert_allclose(stage["total_energy_change_J"], 0, atol=5e-21)
                np.testing.assert_allclose(
                    stage["collector_energy_change_J"],
                    stage["incoming_to_collector_J"] + stage["fiber_to_collector_J"],
                    atol=5e-21,
                )
        dwell, separated = fiber["stages"]
        assert dwell["incoming_to_fiber_J"] > 0
        assert dwell["incoming_to_collector_J"] == 0
        assert dwell["fiber_to_collector_J"] > 0
        assert separated["fiber_to_collector_J"] > 0
        dwell, separated = plate["stages"]
        assert dwell["incoming_to_fiber_J"] == 0
        assert dwell["incoming_to_collector_J"] > 0
        assert dwell["fiber_to_collector_J"] < 0
        assert separated["fiber_to_collector_J"] < 0

