# SPDX-License-Identifier: MIT
from collections import Counter
from itertools import combinations
import importlib.util
import unittest

import numpy as np
from examples.tet4_hyperelastic_junction import L, fixture, prism_oracle, run, virtual_work


class HyperelasticJunctionExample(unittest.TestCase):
    def test_solid_cells_share_faces_without_duplicate_nodes(self):
        for n in (1,2,3):
            bundle, center = fixture(n)
            x, t = bundle.points, bundle.tetrahedra
            volumes = np.abs(np.linalg.det(x[t[:,1:]]-x[t[:,0,None]]))/6
            self.assertEqual(len(np.unique(x,axis=0)),len(x))
            self.assertTrue(np.all(volumes>0))
            self.assertAlmostEqual(sum(volumes)/L**3,5)
            self.assertAlmostEqual(sum(volumes[center])/L**3,1)
            faces = Counter(tuple(sorted(f)) for cell in t for f in combinations(cell,3))
            for i in range(2):
                # Both arm/center interfaces are vertical and have matched triangulations.
                q = (1+i)*L
                joint = [k for f,k in faces.items() if np.allclose(x[list(f),0],q,rtol=0,atol=1e-13)]
                self.assertEqual(joint.count(2), 2*n*n)

    @unittest.skipUnless(importlib.util.find_spec("ngsolve"),"optional NGSolve provider")
    def test_native_free_lateral_and_junction_work(self):
        cases = []
        for jm in (None,.65):
            prism = run(1,4,jm,cross=False,shear=0.)
            np.testing.assert_allclose([prism["U"],prism["Rx"]],prism_oracle(jm),rtol=1e-9)
            junction, work = virtual_work(jm, n=2, steps=4)
            self.assertLess(abs(work),3e-7)
            self.assertLess(junction["max_free_N"],1e-9)
            self.assertLess(junction["moment_Nm"],1e-12)
            self.assertGreater(junction["Jmin"],.8)
            cases.append(junction)
        self.assertGreater(cases[1]["Rx"]/cases[0]["Rx"],1.05)
        self.assertGreater(cases[1]["U"]/cases[0]["U"],1.02)


    @unittest.skipUnless(importlib.util.find_spec("ngsolve"),"optional NGSolve provider")
    def test_matched_inventory_and_material_nonlinearity(self):
        linear, linear_error = virtual_work(None, n=2, steps=4, placement="center", linear=True)
        nh, nh_error = virtual_work(None, n=2, steps=4, placement="center")
        center, center_error = virtual_work(.32, n=2, steps=4, placement="center")
        outer, outer_error = virtual_work(.32, n=2, steps=4, placement="outer")
        for case, error in ((linear,linear_error),(nh,nh_error),(center,center_error),(outer,outer_error)):
            np.testing.assert_allclose(case["material_volumes_m3"],np.array([1.,4.])*L**3,rtol=5e-15)
            self.assertLess(abs(error),3e-7)
            self.assertLess(case["max_free_N"],1e-9)
        self.assertLess(nh["Rx"],linear["Rx"])
        self.assertGreater(center["Rx"],nh["Rx"])
        self.assertGreater(outer["Rx"],center["Rx"])
        self.assertGreater(outer["center_energy_fraction"],center["center_energy_fraction"])
        tiny = [run(2,4,.32,amp=1e-4,shear=0.,placement=location) for location in ("center","outer")]
        np.testing.assert_allclose(tiny[0]["Rx"],tiny[1]["Rx"],rtol=1e-6)
