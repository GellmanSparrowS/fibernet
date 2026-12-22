import unittest
import numpy as np
from examples.force_electrothermal_feedback import run, _checked_conductance


class FeedbackExample(unittest.TestCase):
    def test_equal_cold_drive_and_opposite_feedback(self):
        cases = {mode: [run(mode, geometry, thermal)
                       for geometry, thermal in ((False, False), (False, True), (True, True))]
                 for mode in ("voltage", "current")}
        v, i = cases["voltage"], cases["current"]
        self.assertAlmostEqual(v[0]["power_W"], i[0]["power_W"], places=12)
        self.assertAlmostEqual(v[0]["peak_u_um"], i[0]["peak_u_um"], places=10)
        self.assertTrue(v[0]["power_W"] > v[1]["power_W"] > v[2]["power_W"])
        self.assertTrue(i[0]["power_W"] < i[1]["power_W"] < i[2]["power_W"])
        np.testing.assert_allclose([r["I"] for r in i], i[0]["I"], rtol=1e-11)
        for r in v + i:
            self.assertLess(r["heat_residual_W"], 1e-10)
            self.assertGreater(r["minimum_decay_rate_per_s"], 0)

    def test_validation(self):
        for value in (True, np.bool_(False), [1, True], 0, -1, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _checked_conductance(value)
        for invalid in (True, None, "CURRENT", "power"):
            with self.subTest(mode=invalid), self.assertRaises(ValueError):
                run(invalid, False)
