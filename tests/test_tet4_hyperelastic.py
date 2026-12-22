# SPDX-License-Identifier: MIT
"""Synthetic checks for the optional compressible P1 Tet4 solver."""
from dataclasses import replace
import builtins
import importlib.util
import os
import unittest
from unittest.mock import patch
from typing import get_type_hints

import numpy as np
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_hyperelastic import solve_hyperelastic_tet4

_E, _NU = 36 / 13, 10 / 26  # mu = 1 Pa, K = 4 Pa
_M1, _M2 = 2**63 + 11, 2**63 + 17
_AXES = "xyz"
_A = np.array([[1.15, .18, 0], [0, .96, .04], [.02, 0, 1.06]])

def _bundle(x, cells, tags=None):
    if tags is None:
        tags = [_M1] * len(cells)
    def ids(n, start):
        return np.arange(n, dtype=np.uint64) + np.uint64(2**63 + start)
    return Tet4Bundle(
        np.array(x, dtype=float), np.array(cells), ids(len(x), 1), ids(len(cells), 10001),
        np.array(tags, dtype=np.uint64),
        {k: dict(young_modulus_pa=_E * (1 if k == _M1 else 1.6), poisson_ratio=_NU) for k in set(tags)},
        'm',
    )

def _box_pair():
    return _bundle([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]],
                   [[0, 1, 2, 3], [0, 2, 1, 4]], [_M1, _M2])

def _one():
    return _bundle([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2, 3]])

def _prescribed(bundle, u, mask=None):
    return {int(n): dict(zip(_AXES, map(float, v)))
            for i, (n, v) in enumerate(zip(bundle.node_ids, u)) if mask is None or mask[i]}

def _affine(bundle, deformation, **kwargs):
    points_m = bundle.points * (1e-3 if bundle.length_unit == 'mm' else 1)
    return solve_hyperelastic_tet4(bundle, forces_by_id={}, fixed_dofs_by_id={},
                                  prescribed_displacements_m_by_id=_prescribed(
                                      bundle, points_m @ (deformation - np.eye(3)).T),
                                  **kwargs)

def _weight(F, jm=None):
    j = np.linalg.det(F)
    q = np.sum(F**2) * j**(-2 / 3) - 3
    return (.5 * q if jm is None else -.5 * jm * np.log1p(-q / jm)) + 2 * (j - 1)**2

class DependencyAndAdmission(unittest.TestCase):
    def test_missing_provider_and_validation(self):
        hints = get_type_hints(solve_hyperelastic_tet4)
        self.assertIn('forces_by_id', hints)
        self.assertIn('gent_jm_by_material_id', hints)
        self.assertIn('first_piola_Pa_by_cell', get_type_hints(hints['return']))
        b = _one()
        orig_import = builtins.__import__

        def import_block(name, *args, **kwargs):
            if name.startswith(('ngsolve', 'netgen')):
                raise ImportError("synthetic absent provider")
            return orig_import(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=import_block):
            with self.assertRaisesRegex(ImportError, 'optional NGSolve'):
                _affine(b, _A)
            bad = replace(b, materials={_M1: dict(young_modulus_pa=_E, poisson_ratio=.499)})
            with self.assertRaisesRegex(ValueError, 'compressibility'):
                _affine(bad, _A)
            with self.assertRaisesRegex(ValueError, 'Gent material ID'):
                _affine(b, _A, gent_jm_by_material_id={3: .65})
            with self.assertRaisesRegex(ValueError, 'underconstrained'):
                solve_hyperelastic_tet4(b, forces_by_id={},
                                        fixed_dofs_by_id={int(b.node_ids[0]): tuple(_AXES)})
            with self.assertRaisesRegex(ValueError, 'admitted resolution'):
                _affine(b, np.diag([1+1e-12, 1., 1.]))

_NATIVE = importlib.util.find_spec('ngsolve') is not None
if os.environ.get('FIBERNET_REQUIRE_NATIVE_HYPERELASTIC') == '1' and not _NATIVE:
    raise RuntimeError('native hyperelastic verification requires NGSolve')

@unittest.skipUnless(_NATIVE, "optional NGSolve provider")
class NativeHyperelastic(unittest.TestCase):
    def test_mixed_material_affine_objectivity_and_units(self):
        b = _box_pair()
        opts = dict(gent_jm_by_material_id={_M2: .65}, load_steps=4)
        r = _affine(b, _A, **opts)
        self.assertAlmostEqual(r.strain_energy_J, (_weight(_A) + 1.6 * _weight(_A, .65)) / 6, places=13)
        self.assertEqual(list(r.node_ids), list(b.node_ids))
        self.assertFalse(r.first_piola_Pa_by_cell.flags.writeable)
        self.assertFalse(r.reaction_N.flags.writeable)
        np.testing.assert_allclose(r.jacobian_by_cell, np.linalg.det(_A), rtol=1e-14)
        h = 1e-6
        grad = np.zeros((3, 3))
        for i, j in np.ndindex(3, 3):
            d = np.zeros((3, 3))
            d[i, j] = h
            grad[i, j] = (_weight(_A+d, .65) - _weight(_A-d, .65)) * (1.6 / (2*h))
        np.testing.assert_allclose(r.first_piola_Pa_by_cell[1], grad, atol=1e-9, rtol=1e-8)
        theta = .23
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        obj = _affine(b, rot @ _A, **opts)
        self.assertAlmostEqual(obj.strain_energy_J, r.strain_energy_J, places=13)
        np.testing.assert_allclose(obj.first_piola_Pa_by_cell, rot @ r.first_piola_Pa_by_cell, atol=1e-12)
        p = np.array([4, 1, 2, 0, 3])
        inv = np.argsort(p)
        perm = replace(b, points=b.points[p]*1000, tetrahedra=inv[b.tetrahedra[::-1, ::-1]],
                       node_ids=b.node_ids[p], cell_ids=b.cell_ids[::-1], material_ids=b.material_ids[::-1],
                       length_unit='mm')
        alt = _affine(perm, _A, **opts)
        np.testing.assert_allclose(alt.displacement_m[inv], r.displacement_m, atol=1e-13)
        np.testing.assert_allclose(alt.reaction_N[inv], r.reaction_N, atol=1e-13)
        np.testing.assert_allclose(alt.first_piola_Pa_by_cell[::-1], r.first_piola_Pa_by_cell, atol=1e-12)

    def test_partial_support_dead_force_linear_limit_and_work(self):
        b = _one()
        fix = {int(b.node_ids[k]): axes for k, axes in enumerate([('x', 'y', 'z'), ('y', 'z'), ('z',)])}
        for fx in [1e-5, 1e-3]:
            f = {int(b.node_ids[1]): (fx, 0, 0)}
            r = solve_hyperelastic_tet4(b, forces_by_id=f, fixed_dofs_by_id=fix, load_steps=8)
            np.testing.assert_allclose(r.reaction_N.sum(axis=0), [-fx,0,0], atol=fx*1e-7)
            self.assertLess(r.max_relative_free_residual, 3e-7)
            self.assertLess(abs(r.external_work_trapezoid_J/r.strain_energy_J-1), 2e-5)
            if fx == 1e-5:
                lin = solve_static_tet4(b, forces_by_id=f, fixed_dofs_by_id=fix)
                np.testing.assert_allclose(r.displacement_m, lin.displacement_m, atol=2e-9, rtol=5e-5)
        z = solve_hyperelastic_tet4(b, forces_by_id={}, fixed_dofs_by_id=fix, load_steps=1)
        self.assertEqual(z.strain_energy_J, 0.)
        np.testing.assert_array_equal(z.displacement_m, 0.)

    def test_refuses_inversion_gent_lock_and_hidden_ramp_singularity(self):
        b = _one()
        for F, opts in ((np.diag([-.1,1,1]), {}), (_A, dict(gent_jm_by_material_id={_M1:.02})),
                        (np.diag([-1.,-1.,1.]), {})):
            with self.subTest(F=F):
                with self.assertRaisesRegex(RuntimeError, 'ramp did not converge'):
                    _affine(b, F, load_steps=1, **opts)

    @unittest.skipUnless(os.environ.get('FIBERNET_TEST_HYPERELASTIC_FUSION') == '1',
                         "manual bounded OCC fusion integration test")
    def test_conforming_fused_cylinders_and_guarded_retry(self):
        import ngsolve as ng
        from netgen.occ import Cylinder, OCCGeometry, Pnt, X, Z

        ng.SetNumThreads(1)
        a = Cylinder(Pnt(0,0,0), Z, .23, 1.)
        b = Cylinder(Pnt(-.42,0,.51), X, .23, .84)
        mesh = ng.Mesh(OCCGeometry(a+b).GenerateMesh(maxh=.27))
        x = np.array([list(v.point) for v in mesh.vertices])
        t = [[v.nr for v in e.vertices] for e in mesh.Elements(ng.VOL)]
        b = _bundle(x, t)
        top = np.abs(x[:,2] - 1) < 1e-9
        fixed = {int(n): tuple(_AXES) for n in b.node_ids[np.abs(x[:,2]) < 1e-9]}

        def solve(theta, extension, gm, steps):
            c, s = np.cos(theta), np.sin(theta)
            target = x @ np.array([[c-1,-s,0],[s,c-1,0],[0,0,0]]).T + [0,0,extension]
            return solve_hyperelastic_tet4(
                b, forces_by_id={}, fixed_dofs_by_id=fixed,
                prescribed_displacements_m_by_id=_prescribed(b,target,top),
                gent_jm_by_material_id=gm, load_steps=steps,
            )
        nh = solve(.72, .11, None, 8)
        gent = solve(.72, .11, {_M1:.65}, 8)
        coarse = solve(.72, .11, {_M1:.65}, 1)
        self.assertGreater(coarse.rejected_steps, 0)
        np.testing.assert_allclose(coarse.strain_energy_J, gent.strain_energy_J, rtol=2e-9)
        self.assertGreater(gent.strain_energy_J, 1.015*nh.strain_energy_J)
        self.assertLess(abs(gent.external_work_trapezoid_J/gent.strain_energy_J-1), .005)
        d = 2e-5
        fd = (solve(.72+d, .11, {_M1:.65}, 8).strain_energy_J -
              solve(.72-d, .11, {_M1:.65}, 8).strain_energy_J) / (2*d)
        tor = np.cross((x+gent.displacement_m)[top], gent.reaction_N[top]).sum(axis=0)[2]
        np.testing.assert_allclose(tor, fd, rtol=2e-7)

if __name__ == '__main__':
    unittest.main()
