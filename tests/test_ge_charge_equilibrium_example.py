"""Synthetic actual GE precontact feedback and input guards."""
import importlib.util
import unittest
import numpy as np
from examples.ge_charge_equilibrium import run

class GEChargeEquilibriumExample(unittest.TestCase):
    def test_input_bounds(self):
        for n,steps in ((0,8),(True,8),(5,8),(4,0),(4,True),(4,12)):
            with self.subTest(n=n,steps=steps), self.assertRaises(ValueError):
                run(n,steps)

    @unittest.skipUnless(importlib.util.find_spec("exudyn"),"optional Exudyn provider absent")
    def test_actual_grounded_feedback(self):
        import exudyn
        if exudyn.__version__!="1.14.6":
            self.skipTest("optional example requires Exudyn 1.14.6")
        r=run()
        shift=np.array(r["relaxed_tips_z_um"])-r["frozen_tips_z_um"]
        self.assertGreater(shift[0],.05)
        self.assertLess(shift[1],-.04)
        self.assertGreater(r["min_clearance_um"],10.)
        self.assertLess(r["force_feedback_residual"],1e-6)
        self.assertLess(r["defect_pm"],1.)
        self.assertTrue(np.isfinite(r["strain_energy_J"]))

if __name__=="__main__":
    unittest.main()
