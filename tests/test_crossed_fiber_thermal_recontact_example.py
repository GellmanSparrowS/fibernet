import json
import subprocess
import sys
import unittest


class TestCrossedFiberThermalRecontact(unittest.TestCase):
    def test_source_example(self):
        raw = subprocess.check_output(
            [sys.executable, "-m", "examples.crossed_fiber_thermal_recontact"],
            text=True, timeout=45,
        )
        report = json.loads(raw)
        self.assertEqual(report["contact_faces"], 16)
        left, gap, right = report["stages"]
        self.assertEqual([left["stage"], gap["stage"], right["stage"]],
                         ["left_contact", "separated", "right_contact"])
        self.assertGreater(left["left_heat_J"], 0)
        self.assertEqual(left["right_heat_J"], 0)
        self.assertEqual(gap["left_heat_J"], 0)
        self.assertEqual(gap["right_heat_J"], 0)
        self.assertEqual(right["left_heat_J"], 0)
        self.assertGreater(right["right_heat_J"], 0)
        self.assertLess(right["right_heat_J"], left["left_heat_J"])

