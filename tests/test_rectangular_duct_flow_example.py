import unittest
from examples.rectangular_duct_flow import conforming, exact, slit_control, voxel


class DuctExample(unittest.TestCase):
    def test_analytic_and_discrete_oracles(self):
        self.assertEqual(exact(.683,.293),exact(.293,.683))
        self.assertAlmostEqual(exact(1.366,.586)/exact(.683,.293),16.)
        for offset in (.5,.81):
            actual,wanted=slit_control(24,offset)
            self.assertAlmostEqual(actual/wanted,1.,places=10)

    def test_grid_phase_wall_representation(self):
        a,b=[voxel(24,x) for x in (.5,.81)]
        self.assertGreater(a["physical_error_pct"],20)
        self.assertLess(b["physical_error_pct"],-5)
        for r in (a,b):
            self.assertLess(abs(r["sampled_width_error_pct"]),8)
            self.assertLess(r["energy_error"],1e-8)

    def test_optional_conforming_duct(self):
        try:
            import ngsolve
            if ngsolve.__version__!="6.2.2608":
                self.skipTest("requires NGSolve 6.2.2608")
        except (ImportError,OSError) as exc:
            self.skipTest(str(exc))
        r=conforming((10,5,3))
        self.assertLess(abs(r["physical_error_pct"]),1.)
        self.assertLess(r["mass_error"],1e-8)
        self.assertLess(r["power_relative"],1e-8)
