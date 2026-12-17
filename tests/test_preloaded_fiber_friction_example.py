# SPDX-License-Identifier: MIT
import json
import subprocess
import sys
import unittest


class TestPreloadedFiberFriction(unittest.TestCase):
    def test_work_balance(self):
        raw = subprocess.check_output(
            [sys.executable, "-m", "examples.preloaded_fiber_friction"],
            text=True, timeout=45,
        )
        report = json.loads(raw)
        self.assertEqual(report["active_contacts"], 4)
        for label in ("zero_friction", "sticking"):
            case = report[label]
            self.assertLess(abs(case["actuator_work_nN_um"]), 1e-10)
            self.assertLess(abs(case["slip_dissipation_nN_um"]), 1e-9)
        slide = report["sliding"]
        self.assertAlmostEqual(slide["slip_dissipation_nN_um"], .03893006, places=6)
        self.assertAlmostEqual(slide["stored_energy_nN_um"], .00457288, places=6)
        self.assertLess(slide["max_energy_residual_nN_um"], 3e-7)
        self.assertAlmostEqual(
            slide["actuator_work_nN_um"],
            slide["stored_energy_nN_um"] + slide["slip_dissipation_nN_um"],
            places=6,
        )



    def test_scaled_retry_preserves_coulomb_disks_and_solution(self):
        from unittest import mock

        import numpy as np
        from examples import preloaded_fiber_friction as example

        # Two directions per contact: one sticks, one slips, one has zero cap.
        K = np.diag([1., 1., 1200., 1200., 5., 5.])
        K[0, 2] = K[2, 0] = 0.25
        K[1, 3] = K[3, 1] = 0.25
        caps = np.array([0.3, 0.2, 0.0])
        expected = np.array([0.12, -0.16, 0.12, 0.16, 0., 0.])
        slip = np.array([0., 0., 0.036, 0.048, 0.11, -0.02])
        rhs = K @ expected + slip
        with mock.patch.object(
            example, "_project_scaled_tractions", wraps=example._project_scaled_tractions
        ) as fallback:
            actual = example._project_tractions(
                K, rhs, np.zeros(6), caps, np.linalg.eigvalsh(K)[-1]
            )
            fallback.assert_called_once()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)
        delta = rhs - K @ actual
        self.assertAlmostEqual(
            actual @ delta, caps @ np.linalg.norm(delta.reshape(-1, 2), axis=1), places=11
        )

        # A different orthonormal basis for each tangent plane changes no result.
        rotation = np.zeros_like(K)
        for i, angle in enumerate((0.3, -0.7, 1.4)):
            c, s = np.cos(angle), np.sin(angle)
            rotation[2*i : 2*i+2, 2*i : 2*i+2] = ((c, -s), (s, c))
        rotated = rotation @ K @ rotation.T
        result = example._project_tractions(
            rotated, rotation @ rhs, np.zeros(6), caps, np.linalg.eigvalsh(rotated)[-1]
        )
        np.testing.assert_allclose(rotation.T @ result, expected, rtol=0, atol=1e-11)



    def test_small_update_without_equilibrium_retries(self):
        from unittest import mock

        import numpy as np
        from examples import preloaded_fiber_friction as example

        # A tiny global step can leave a large sticking-disk residual.
        for first, cap in ((1.0, 0.10), (1e8, 5.5e-10)):
            with self.subTest(first=first), mock.patch.object(
                example, "_project_scaled_tractions", wraps=example._project_scaled_tractions
            ) as retry:
                operator = np.diag([first, first, 1e12, 1e12])
                rhs = np.array([0.05, 0.0, 0.02, 0.0])
                traction = example._project_tractions(
                    operator, rhs, np.zeros(4), np.array([cap, 0.0]), 1e12
                )
                retry.assert_called_once()
                np.testing.assert_allclose(
                    rhs - operator @ traction, [0.0, 0.0, 0.02, 0.0],
                    rtol=0, atol=1e-12,
                )

    def test_scaled_retry_converges_for_strongly_coupled_sticking_contacts(self):
        import numpy as np
        from examples import preloaded_fiber_friction as example

        operator = np.eye(6)
        operator[:2, 2:4] = operator[2:4, :2] = .995 * np.eye(2)
        caps = np.array([.4, .4, .2])
        expected = np.array([.12, -.16, -.12, .16, .12, .16])
        slide = np.array([0., 0., 0., 0., .036, .048])
        rhs = operator @ expected + slide
        result = example._project_tractions(
            operator, rhs, np.zeros(6), caps, np.linalg.eigvalsh(operator)[-1]
        )
        np.testing.assert_allclose(result, expected, rtol=0, atol=3e-9)
        step = rhs - operator @ result
        self.assertAlmostEqual(
            result @ step, caps @ np.linalg.norm(step.reshape(-1, 2), axis=1), places=11
        )

    def test_scaled_retry_keeps_plain_solution_near_singular_coupling(self):
        import numpy as np
        from examples import preloaded_fiber_friction as example

        r = 16.853564965186237
        K = np.diag([1.0, 1.0, r, r])
        K[:2, 2:] = K[2:, :2] = .9999964748222976 * np.sqrt(r) * np.eye(2)
        caps = np.array([.6963456688914448, .6105795050039887])
        rhs = np.array([.17326947441324592, -.1559663461521268,
                        .5898070768453181, -.9032781012356281])
        traction = example._project_tractions(
            K, rhs, np.zeros(4), caps, np.linalg.eigvalsh(K)[-1]
        )
        blocks = np.linalg.norm(traction.reshape(-1, 2), axis=1)
        self.assertTrue(np.all(blocks <= caps + 1e-14))
        step = rhs - K @ traction
        self.assertAlmostEqual(
            traction @ step, caps @ np.linalg.norm(step.reshape(-1, 2), axis=1), places=10
        )
