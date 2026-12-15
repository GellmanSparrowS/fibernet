# SPDX-License-Identifier: MIT
import json
import subprocess
import sys
import unittest


class TestPreloadedFiberFriction(unittest.TestCase):
    def test_work_balance(self):
        raw = subprocess.check_output(
            [sys.executable, "-m", "examples.preloaded_fiber_friction"],
            text=True, timeout=45,
        )
        report = json.loads(raw)
        self.assertEqual(report["active_contacts"], 4)
        for label in ("zero_friction", "sticking"):
            case = report[label]
            self.assertLess(abs(case["actuator_work_nN_um"]), 1e-10)
            self.assertLess(abs(case["slip_dissipation_nN_um"]), 1e-9)
        slide = report["sliding"]
        self.assertAlmostEqual(slide["slip_dissipation_nN_um"], .03893006, places=6)
        self.assertAlmostEqual(slide["stored_energy_nN_um"], .00457288, places=6)
        self.assertLess(slide["max_energy_residual_nN_um"], 3e-7)
        self.assertAlmostEqual(
            slide["actuator_work_nN_um"],
            slide["stored_energy_nN_um"] + slide["slip_dissipation_nN_um"],
            places=6,
        )

