import unittest
import numpy as np
from examples.precontact_pullin import Trial, oracle


class PullInExample(unittest.TestCase):
    def test_oracle_and_equal_charge(self):
        a=oracle()
        self.assertGreater(a["tangents_N_m"][0],0)
        self.assertLess(a["tangents_N_m"][1],0)
        t=Trial(6)
        lo,hi=(t.verify(w) for w in (12.99243,17.44597))
        self.assertAlmostEqual(lo["primary_absolute_charge_pC"],hi["primary_absolute_charge_pC"],places=7)
        self.assertGreater(lo["min_elastic_scaled_tangent"],0)
        self.assertLess(hi["min_elastic_scaled_tangent"],0)
        self.assertGreater(hi["min_gap_um"],4)
        self.assertLess(hi["electro_energy_error"],1e-7)

    def test_trial_guards(self):
        with self.assertRaises(ValueError):
            Trial(4)
        t=Trial(6,.3)
        u=np.zeros(36)
        u[19]=-22
        u[20]=-12
        with self.assertRaisesRegex(ValueError,"inter-fiber"):
            t.load(u)
