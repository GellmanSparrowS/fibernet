import json
from pathlib import Path
import subprocess
import sys
import unittest


class TestFixedChargeSuspendedFiber(unittest.TestCase):
    def test_source_example(self):
        text = subprocess.check_output(
            [sys.executable, "-m", "examples.fixed_charge_suspended_fiber"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            timeout=120,
        )
        report = json.loads(text)
        bare = report["bare"]
        coated = report["dielectric_covered"]
        self.assertEqual(report["reference_charge_pC_per_m"], 24.0)
        self.assertAlmostEqual(bare["gravity_only_midspan_gap_um"], 44.26, delta=0.01)
        self.assertEqual(bare["gravity_only_midspan_gap_um"], coated["gravity_only_midspan_gap_um"])
        # Independent smooth, single-mode quadrature: 21.887 and 27.014 pC/m.
        self.assertAlmostEqual(bare["turnover_charge_pC_per_m"], 21.887, delta=0.15)
        self.assertAlmostEqual(coated["turnover_charge_pC_per_m"], 27.014, delta=0.15)
        self.assertIsNone(bare["tracked_stable_gap_at_reference_charge_um"])
        self.assertAlmostEqual(coated["tracked_stable_gap_at_reference_charge_um"], 22.107, delta=0.2)
