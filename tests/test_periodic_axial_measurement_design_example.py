"""Fast layout, noise-pairing and numerical sensitivity controls."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np


class PeriodicAxialMeasurementDesignExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ex=Path(__file__).resolve().parents[1]/"examples"
        with patch.object(sys,"path",[str(ex),*sys.path]):
            cls.api=runpy.run_path(str(ex/"periodic_axial_measurement_design.py"))

    def test_equal_readout_budget_paired_draws_and_unused_holdout(self):
        force,diameter=self.api["readouts"]()
        draw=self.api["paired_noise"]
        self.assertEqual(len(force),8)
        self.assertEqual(len(diameter),8)
        self.assertEqual(force[:6],diameter[:6])
        self.assertEqual([q[:2] for q in force],[q[:2] for q in diameter])
        self.assertEqual(len(set(force)),8)
        self.assertEqual(len(set(diameter)),8)
        self.assertNotIn("H",{r[0] for r in force+diameter})
        np.testing.assert_array_equal(draw(force,211)[:6],draw(diameter,211)[:6])
        np.testing.assert_array_equal(draw(force,211),draw(force[::-1],211)[::-1])
        self.assertFalse(np.array_equal(draw(force,211),draw(force,397)))
        np.testing.assert_array_equal(self.api["noise_sigma"](force),[25.]*6+[.00018]*2)
        np.testing.assert_array_equal(self.api["noise_sigma"](diameter),[25.]*6+[.002]*2)

    def test_known_linear_sensitivity_and_rank_deficient_fisher(self):
        rows=(("A",.1,"Pxx"),("M",.2,"f1"),("M",.3,"d7"))
        A=np.array([[3.,2.,1.],[0.,4.,1.],[2.,0.,1.]])
        exact=lambda theta,unused: A@theta
        j=self.api["scaled_jacobian"](exact,np.ones(3),rows)
        expected=A*self.api["SCALE"]/self.api["noise_sigma"](rows)[:,None]
        np.testing.assert_allclose(j,expected,rtol=3e-10,atol=0)
        rank,cond,s=self.api["fisher_summary"](j)
        self.assertEqual(rank,3)
        self.assertAlmostEqual(cond,np.linalg.cond(expected),places=5)
        rank,cond,s=self.api["fisher_summary"](j[:,[0,1,1]])
        self.assertEqual(rank,2)
        self.assertEqual(cond,float("inf"))


    def test_one_real_loading_state_matches_continuation(self):
        observe=self.api["measurement_model"]()
        theta=self.api["TRUTH"]
        rows=tuple(("M",.145,c) for c in ("Pxx","f1","d1"))
        direct=observe(theta,rows)
        replay=observe(theta,rows,replay=True)
        self.assertGreater(direct[0],0.)
        self.assertGreater(direct[1],0.)
        self.assertGreater(direct[2],0.)
        self.assertLess(direct[2],1.)
        np.testing.assert_allclose(direct,replay,rtol=1e-10)
