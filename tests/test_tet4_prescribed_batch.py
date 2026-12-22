"""Shared prescribed Tet4 cases keep validated masks and full reactions."""
from itertools import permutations, product
import unittest
from unittest.mock import patch

import numpy as np

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim import tet4


def _fixture():
    x = np.array(list(product(range(3), repeat=3)), dtype=float) / 2
    ix = np.arange(len(x)).reshape(3, 3, 3)
    tets = []
    for start in product(range(2), repeat=3):
        for axes in permutations(range(3)):
            p = np.array(start)
            tet = [ix[tuple(p)]]
            for a in axes:
                p[a] += 1
                tet.append(ix[tuple(p)])
            tets.append(tet)
    ids = np.arange(len(x), dtype=np.uint64) + np.uint64(2**55)
    bundle = Tet4Bundle(
        x, np.array(tets), ids, np.arange(len(tets), dtype=np.uint64),
        np.ones(len(tets), dtype=np.uint64),
        {1: {"young_modulus_pa": 1e9, "poisson_ratio": .27}}, "mm",
    )
    caps = [np.flatnonzero(x[:, 0] == i) for i in (0., 1.)]
    centers = 1e-3 * np.array([[0., .5, .5], [1., .5, .5]])

    def prescribe(q):
        return {
            int(ids[k]): dict(zip("xyz", rigid[:3] + np.cross(
                rigid[3:] / 1e-3, x[k] * 1e-3 - origin)))
            for cap, rigid, origin in zip(caps, q.reshape(2, 6), centers)
            for k in cap
        }

    def wrench(reactions):
        return np.concatenate([
            np.r_[reactions[cap].sum(0), np.cross(
                x[cap] * 1e-3 - origin, reactions[cap]).sum(0) / 1e-3]
            for cap, origin in zip(caps, centers)
        ])

    return bundle, prescribe, wrench


class Tet4PrescribedBatchTest(unittest.TestCase):
    def test_12_rigid_probe_cases_share_factor_and_holdout(self):
        bundle, prescribe, wrench = _fixture()
        scale = 1e-7
        cols = [prescribe(v * scale) for v in np.eye(12)]
        # All-zero prescribed values still hold the same axes.
        cases = cols + [prescribe(np.zeros(12))]
        with patch.object(tet4, "_assemble", wraps=tet4._assemble) as assembly, patch.object(
                tet4, "_factor_band", wraps=tet4._factor_band) as factor:
            got = tet4.solve_static_tet4_load_cases(
                bundle, force_cases=[{} for _ in cases], fixed_dofs_by_id={},
                prescribed_displacement_cases_m_by_id=cases,
            )
        self.assertEqual((assembly.call_count, factor.call_count), (1, 1))
        for z, motion in zip(got, cases):
            expected = tet4.solve_static_tet4(
                bundle, forces_by_id={}, fixed_dofs_by_id={},
                prescribed_displacements_m_by_id=motion,
            )
            self.assertTrue(np.array_equal(z.node_ids, expected.node_ids))
            self.assertTrue(np.array_equal(z.displacement_m, expected.displacement_m))
            self.assertTrue(np.array_equal(z.reaction_N, expected.reaction_N))
            self.assertEqual(z.strain_energy_J, expected.strain_energy_J)
        self.assertEqual(got[-1].strain_energy_J, 0.)
        self.assertFalse(np.shares_memory(got[0].node_ids, got[-1].node_ids))
        K = np.column_stack([wrench(z.reaction_N) for z in got[:12]]) / scale
        eig = np.linalg.eigvalsh(.5 * (K + K.T))
        self.assertLess(max(abs(eig[:6])), 1e-9 * eig[-1])
        self.assertGreater(eig[6], 1e-5 * eig[-1])
        q = scale * np.array([.13, -.38, .72, .29, .15, -.23,
                              -.71, .44, .34, -.15, .38, -.73])
        z = tet4.solve_static_tet4(
            bundle, forces_by_id={}, fixed_dofs_by_id={},
            prescribed_displacements_m_by_id=prescribe(q),
        )
        f = wrench(z.reaction_N)
        self.assertLess(np.linalg.norm(K @ q - f) / np.linalg.norm(f), 1e-9)
        self.assertAlmostEqual(.5 * (q @ K @ q) / z.strain_energy_J, 1., places=9)

    def test_mixed_force_motion_and_field_recovery(self):
        bundle, prescribe, _ = _fixture()
        u = prescribe(np.arange(12) * 1e-8)
        v = prescribe(-np.arange(12) * 2e-8)
        free = next(int(key) for key in bundle.node_ids if int(key) not in u)
        forces = [{free: [1e-6, 0., 2e-6]}, {}]
        got = tet4.solve_static_tet4_load_cases(
            bundle, force_cases=forces, fixed_dofs_by_id={}, return_cell_fields=True,
            prescribed_displacement_cases_m_by_id=(u, v),
        )
        for f, q, z in zip(forces, (u, v), got):
            expected = tet4.solve_static_tet4(
                bundle, forces_by_id=f, fixed_dofs_by_id={},
                prescribed_displacements_m_by_id=q, return_cell_fields=True,
            )
            self.assertTrue(np.array_equal(z.reaction_N, expected.reaction_N))
            self.assertTrue(np.array_equal(z.cell_fields.stress_Pa, expected.cell_fields.stress_Pa))
            self.assertEqual(z.strain_energy_J, expected.strain_energy_J)

    def test_legacy_force_only_signed_cases(self):
        bundle, prescribe, _ = _fixture()
        held = dict.fromkeys(prescribe(np.zeros(12)), ("x", "y", "z"))
        free = next(int(key) for key in bundle.node_ids if int(key) not in held)
        cases = [{free: [1e-6 * i, -2e-7 * i, 3e-7]} for i in range(8)]
        got = tet4.solve_static_tet4_load_cases(
            bundle, force_cases=cases, fixed_dofs_by_id=held,
        )
        explicitly_empty = tet4.solve_static_tet4_load_cases(
            bundle, force_cases=cases, fixed_dofs_by_id=held,
            prescribed_displacement_cases_m_by_id=[{} for _ in cases],
        )
        for z, empty, f in zip(got, explicitly_empty, cases):
            expected = tet4.solve_static_tet4(bundle, forces_by_id=f, fixed_dofs_by_id=held)
            self.assertTrue(np.array_equal(z.displacement_m, expected.displacement_m))
            self.assertTrue(np.array_equal(z.reaction_N, expected.reaction_N))
            self.assertEqual(z.strain_energy_J, expected.strain_energy_J)
            self.assertTrue(np.array_equal(empty.reaction_N, expected.reaction_N))

    def test_invalid_late_case_fails_before_assembly_and_legacy_limits_hold(self):
        bundle, prescribe, _ = _fixture()
        good = prescribe(np.ones(12) * 1e-7)
        other = good.copy()
        other.pop(next(iter(other)))
        held = dict.fromkeys(good, ("x", "y", "z"))
        with patch.object(tet4, "_assemble", side_effect=AssertionError("unexpected assembly")):
            with self.assertRaisesRegex(ValueError, "identical Cartesian axes"):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=({}, {}), fixed_dofs_by_id={},
                    prescribed_displacement_cases_m_by_id=(good, other),
                )
            with self.assertRaises(ValueError):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=({}, {int(bundle.node_ids[-1]) + 1: [1., 0., 0.]}),
                    fixed_dofs_by_id={}, prescribed_displacement_cases_m_by_id=(good, good),
                )
            with self.assertRaisesRegex(ValueError, "match force_cases"):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=({}, {}), fixed_dofs_by_id={},
                    prescribed_displacement_cases_m_by_id=(good,),
                )
            with self.assertRaisesRegex(ValueError, "banded solver"):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=({},), fixed_dofs_by_id={}, solver="amg-cg",
                    prescribed_displacement_cases_m_by_id=(good,),
                )
            with self.assertRaisesRegex(ValueError, "1 to 48"):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=[{}] * 49, fixed_dofs_by_id={},
                    prescribed_displacement_cases_m_by_id=[good] * 49,
                )
            with self.assertRaisesRegex(ValueError, "1 to 8"):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=[{}] * 9, fixed_dofs_by_id={},
                )
            with self.assertRaisesRegex(ValueError, "1 to 8 mappings without prescribed axes"):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=[{}] * 9, fixed_dofs_by_id=held,
                    prescribed_displacement_cases_m_by_id=[{}] * 9,
                )
            with self.assertRaisesRegex(ValueError, "prescribed displacement entries must map"):
                tet4.solve_static_tet4_load_cases(
                    bundle, force_cases=[{}] * 9, fixed_dofs_by_id=held,
                    prescribed_displacement_cases_m_by_id=[{next(iter(good)): {}}] * 9,
                )


if __name__ == "__main__":
    unittest.main()
