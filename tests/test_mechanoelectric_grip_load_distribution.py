"""Exercise the matched-grip source example through its public workflow."""
import json
from pathlib import Path
import subprocess
import sys
import unittest


class GripLoadDistributionExample(unittest.TestCase):
    def test_reversal_and_non_reversal_at_equal_resultants(self):
        path = Path(__file__).with_name("mechanoelectric_grip_load_distribution.py")
        if not path.is_file():
            path = path.parent.parent / "examples" / path.name
        result = subprocess.run([sys.executable, str(path)], check=True,
                                capture_output=True, text=True, timeout=60)
        small, wide = json.loads(result.stdout)
        self.assertEqual([x["members"] for x in (small, wide)], [248, 472])
        for sample in (small, wide):
            self.assertEqual(sample["axis_order"], ["x", "y", "z"])
            for original, redistributed in zip(sample["contrast_pure_axial_pp"][1:],
                                               sample["contrast_statically_equivalent_pp"][1:]):
                self.assertGreater(original, 0.0015)
                self.assertLess(redistributed, original)
        self.assertTrue(all(v < -0.004 for v in small["contrast_statically_equivalent_pp"][1:]))
        self.assertTrue(all(v > 0.0008 for v in wide["contrast_statically_equivalent_pp"][1:]))


if __name__ == "__main__":
    unittest.main()
