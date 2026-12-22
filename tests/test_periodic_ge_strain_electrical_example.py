import unittest
import numpy as np
from examples.periodic_ge_strain_electrical import electrical, length, run


class GeElectricalExample(unittest.TestCase):
    def test_reference_areas_and_independent_transport(self):
        a, p, current = electrical(np.eye(3)*1e-3, length, False)
        b, q, other = electrical(np.eye(3)*1e-3, length, True)
        np.testing.assert_allclose(a,b,rtol=1e-12)
        np.testing.assert_allclose(current,other,rtol=1e-12)
        self.assertAlmostEqual(p,q)
        with self.assertRaises(ValueError):
            run(True)

    def test_optional_native_directions(self):
        try:
            out=run()
        except ImportError as exc:
            if "optional exudyn extra" not in str(exc) and "requires Exudyn 1.14.6" not in str(exc):
                raise
            self.skipTest(str(exc))
        self.assertEqual([(r["mode"],r["volume"]) for r in out],
                         [("axial",False),("axial",True),("shear",False),("shear",True)])
        self.assertLess(out[1]["relaxed_xx"],out[0]["relaxed_xx"])
        self.assertGreater(out[1]["peak_current_shift_pct"],.5)
        self.assertLess(out[3]["tensor_relaxed_vs_affine_pct"],.02)
        self.assertLess(max(r["work_rel"] for r in out),.001)
