# SPDX-License-Identifier: MIT
"""Synthetic checks for the free-lateral polymer prism example."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "examples" / "hyperelastic_tet4_free_lateral.py"
SPEC = importlib.util.spec_from_file_location("hyperelastic_tet4_free_lateral", PATH)
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


class FreeLateralPolymerExample(unittest.TestCase):
    def test_scalar_stationarity_and_condensed_tangent(self):
        for lam, E, nu, jm in example.CASES:
            ref=example.free_lateral(lam,E,nu,jm)
            h=1e-5
            left=example.free_lateral(lam-h,E,nu,jm)
            right=example.free_lateral(lam+h,E,nu,jm)
            self.assertAlmostEqual((right["W"]-left["W"])/(2*h*ref["P"]),1.,places=7)
            self.assertAlmostEqual((right["P"]-left["P"])/(2*h*ref["Kax"]),1.,places=7)
            self.assertLess(abs(ref["lateral_gradient"])/E,1e-12)
            self.assertAlmostEqual(example.free_lateral(1.,E,nu,jm)["Kax"]/E,1.,places=13)
        for invalid in (0.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                example.free_lateral(1.1,1e6,.3,invalid)

    def test_public_refuses_nearly_incompressible_tet4(self):
        with self.assertRaisesRegex(ValueError,"compressibility"):
            example.tet4_prism(1,1.02,1e6,.499)

    def test_native_free_lateral_patch(self):
        try:
            import ngsolve  # noqa: F401
        except (ImportError,OSError):
            self.skipTest("optional NGSolve/Netgen backend is unavailable")
        for case in example.CASES:
            for n in (1,2):
                with self.subTest(case=case,n=n):
                    ans=example.compare(n,*case)
                    self.assertLess(ans["max_displacement_error_m"],1e-10)
                    self.assertAlmostEqual(ans["solved_lateral_stretch"]/ans["lateral_stretch"],1.,places=7)
                    self.assertAlmostEqual(ans["reaction_Pa"]/ans["analytic_Pa"],1.,places=6)
                    self.assertAlmostEqual(ans["energy_J_per_m3"]/ans["analytic_energy_J_per_m3"],1.,places=6)
                    self.assertLess(ans["max_lateral_traction_Pa"]/abs(ans["analytic_Pa"]),1e-6)

    def test_native_distinguishes_step_refusal_from_imposed_lock(self):
        try:
            import ngsolve  # noqa: F401
        except (ImportError,OSError):
            self.skipTest("optional NGSolve/Netgen backend is unavailable")
        lam, E, nu, jm=1.30,3e6,.30,.08
        ref=example.free_lateral(lam,E,nu,jm)
        self.assertGreater(ref["z"],.1)
        # Coarse ramp may refuse, but refinement must reach the admissible free solution.
        try:
            coarse=example.compare(1,lam,E,nu,jm,load_steps=12)
        except RuntimeError as exc:
            self.assertIn("no state returned",str(exc))
        else:
            self.assertAlmostEqual(coarse["reaction_Pa"]/ref["P"],1.,places=6)
        fine=example.compare(1,lam,E,nu,jm,load_steps=96)
        self.assertAlmostEqual(fine["reaction_Pa"]/ref["P"],1.,places=6)
        self.assertAlmostEqual(fine["energy_J_per_m3"]/ref["W"],1.,places=6)
        x,t=example.mesh(1)
        ids=np.arange(2**63+50,2**63+50+len(x),dtype=np.uint64)
        bundle=example.Tet4Bundle(x,t,ids,np.arange(len(t)),np.ones(len(t),dtype=int),
            {1:dict(young_modulus_pa=E,poisson_ratio=nu)},"mm")
        self.assertGreater((lam**2+2)*lam**(-2/3)-3,jm)
        prescribed={int(i):dict(x=(lam-1)*p[0]*1e-3,y=0.,z=0.) for i,p in zip(ids,x)}
        with self.assertRaisesRegex(RuntimeError,"no state returned"):
            example.solve_hyperelastic_tet4(bundle,forces_by_id={},fixed_dofs_by_id={},
                prescribed_displacements_m_by_id=prescribed,gent_jm_by_material_id={1:jm})


if __name__=="__main__":
    unittest.main()
