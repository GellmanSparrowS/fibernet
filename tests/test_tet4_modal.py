import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np
from scipy.sparse.linalg import ArpackError
from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _lattice
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_modal import solve_modal_tet4


class NativeModalPilot(unittest.TestCase):
    def test_one_tetrahedron_repeated_shear_frequency(self):
        E, nu, rho, h = 1.e9, .28, 1200., .01
        b = Tet4Bundle(
            np.array([[0.,0.,0.],[h,0.,0.],[0.,h,0.],[0.,0.,h]]),
            np.array([[0,1,2,3]]), np.array([10,20,30,40]), np.array([5]), np.array([7]),
            {7: {'young_modulus_pa': E, 'poisson_ratio': nu}}, 'm')
        fixed = dict.fromkeys((10,20,30), ('x','y','z'))
        m=solve_modal_tet4(b, fixed_dofs_by_id=fixed,
                          density_kg_per_m3_by_material={7:rho}, mode_count=2)
        G=E/(2*(1+nu))
        f=np.sqrt(10*G/rho/h**2)/(2*np.pi)
        np.testing.assert_allclose(m.frequencies_hz,[f,f],rtol=1e-11)
        self.assertAlmostEqual(m.total_mass_kg,rho*h**3/6)
        self.assertEqual(m.node_ids,(10,20,30,40))
        self.assertTrue(np.all(m.modes[:,:3,:]==0.))
        self.assertTrue(np.all(np.abs(m.modes[:,3,2])<1e-9))
        self.assertFalse(m.modes.flags.writeable)

    def test_complete_solid_invariance_under_row_order_units_and_density(self):
        p,t=_lattice()
        b=_bundle(p,t,'uniform')
        minx=min(p[:,0])
        fixed={int(i):('x','y','z') for i,v in zip(b.node_ids,p) if v[0]==minx}
        rhos=dict.fromkeys(b.materials,1000.)
        opts=dict(fixed_dofs_by_id=fixed,density_kg_per_m3_by_material=rhos)
        r=solve_modal_tet4(b,**opts)
        self.assertEqual(r.modes.shape,(6,387,3))
        order=np.arange(len(p)-1,-1,-1)
        r2=solve_modal_tet4(replace(b,points=p[order]*.001,node_ids=b.node_ids[order],
                                    tetrahedra=np.argsort(order)[b.tetrahedra[::-1]],
                                    cell_ids=b.cell_ids[::-1],material_ids=b.material_ids[::-1],
                                    length_unit='m'),**opts)
        np.testing.assert_allclose(r2.frequencies_hz,r.frequencies_hz,rtol=1e-11)
        np.testing.assert_allclose(r2.total_mass_kg,r.total_mass_kg,rtol=1e-12)
        opts['density_kg_per_m3_by_material']={key:4*value for key,value in rhos.items()}
        r3=solve_modal_tet4(b,**opts)
        np.testing.assert_allclose(r3.frequencies_hz*2,r.frequencies_hz,rtol=1e-11)

    def test_fail_closed_invalid_material_or_rigid_constraints(self):
        p,t=_lattice()
        b=_bundle(p,t,'uniform')
        fixed={int(i):('x','y','z') for i,v in zip(b.node_ids,p) if v[0]==min(p[:,0])}
        for d in ({},{0:1.},{1:-1.},{1:True},{1:float('inf')}):
            with self.subTest(density=d), self.assertRaises(ValueError):
                solve_modal_tet4(b,fixed_dofs_by_id=fixed,density_kg_per_m3_by_material=d)
        with self.assertRaisesRegex(ValueError,'rigid|underconstrained'):
            solve_modal_tet4(b,fixed_dofs_by_id={int(b.node_ids[0]):('x',)},
                             density_kg_per_m3_by_material=dict.fromkeys(b.materials,1000.))

    def test_diagnostics_for_allocation_budget_and_arpack_failure(self):
        p,t=_lattice()
        b=_bundle(p,t,'uniform')
        fixed={int(i):('x','y','z') for i,v in zip(b.node_ids,p) if v[0]==min(p[:,0])}
        density=dict.fromkeys(b.materials,1000.)
        with patch('fibernet.sim.tet4._MAX_FACTOR_ENTRIES',1), patch(
                'fibernet.sim.tet4._assemble', side_effect=AssertionError('assemble must not run')):
            with self.assertRaisesRegex(ValueError,'factor-entry budget'):
                solve_modal_tet4(b,fixed_dofs_by_id=fixed,density_kg_per_m3_by_material=density)
        with patch('fibernet.sim.tet4_modal.eigsh',side_effect=ArpackError(-1)):
            with self.assertRaisesRegex(ValueError,'did not converge'):
                solve_modal_tet4(b,fixed_dofs_by_id=fixed,density_kg_per_m3_by_material=density)

    def test_explicit_iterative_modal_matches_default(self):
        try:
            import pyamg
        except ImportError:
            self.skipTest('requires solid-iterative')
        p, t = _lattice()
        b = _bundle(p, t, 'stiff_half')
        fixed = dict.fromkeys(map(int, b.node_ids[p[:, 0] == p[:, 0].min()]), ('x', 'y', 'z'))
        density = dict.fromkeys(b.materials, 1250.)
        opts = dict(fixed_dofs_by_id=fixed, density_kg_per_m3_by_material=density)
        band = solve_modal_tet4(b, **opts)
        amg = solve_modal_tet4(b, solver='amg-cg', **opts)
        np.testing.assert_allclose(amg.frequencies_hz, band.frequencies_hz, rtol=1e-9)
        np.testing.assert_equal(amg.node_ids, band.node_ids)
        self.assertEqual(amg.total_mass_kg, band.total_mass_kg)
        self.assertFalse(amg.modes.flags.writeable)

    def test_iterative_modal_admission_precedes_assembly(self):
        p, t = _lattice()
        b = _bundle(p, t, 'uniform')
        kwargs = dict(fixed_dofs_by_id={}, density_kg_per_m3_by_material={})
        with self.assertRaisesRegex(ValueError, 'solver must be'):
            solve_modal_tet4(b, solver='automatic', **kwargs)
        with patch('fibernet.sim.tet4._owned_amg_mesh',
                   side_effect=AssertionError('oversized mesh must not be copied')):
            for oversized in (replace(b, points=np.zeros((8001, 3))),
                              replace(b, tetrahedra=np.zeros((30001, 4), dtype=np.int64))):
                with self.assertRaisesRegex(ValueError, 'iterative Tet4 modal mesh limits'):
                    solve_modal_tet4(oversized, solver='amg-cg', **kwargs)

    def test_iterative_modal_reports_missing_optional_provider(self):
        import sys

        p, t = _lattice()
        b = _bundle(p, t, 'uniform')
        fixed = dict.fromkeys(map(int, b.node_ids[p[:, 0] == p[:, 0].min()]), ('x', 'y', 'z'))
        density = dict.fromkeys(b.materials, 1250.)
        with patch.dict(sys.modules, {'pyamg': None}):
            with self.assertRaisesRegex(ImportError, 'solid-iterative'):
                solve_modal_tet4(b, fixed_dofs_by_id=fixed,
                                 density_kg_per_m3_by_material=density, solver='amg-cg')

    def test_iterative_modal_refuses_bad_inverse_or_excess_calls(self):
        from types import SimpleNamespace
        from scipy import sparse

        p, t = _lattice()
        b = _bundle(p, t, 'uniform')
        held = p[:, 0] == p[:, 0].min()
        fixed = dict.fromkeys(map(int, b.node_ids[held]), ('x', 'y', 'z'))
        free = np.flatnonzero(np.repeat(~held, 3))
        density = dict.fromkeys(b.materials, 1250.)
        plan = SimpleNamespace(free=free)
        matrix = sparse.eye(len(free), format='csr')

        def take_inverse(*args, OPinv, **kwargs):
            for _ in range(193):
                OPinv @ np.ones(len(free))
            self.fail('expected the iterative modal admission checks to stop the solve')

        with patch('fibernet.sim.tet4._assemble_amg_system', return_value=(plan, None, None)):
            for inverse, message in ((np.zeros_like, 'inverse failed residual check'),
                                     (np.copy, 'inverse budget exceeded')):
                with self.subTest(message=message), patch(
                        'fibernet.sim.tet4._prepare_fixed_solve',
                        return_value=(1., matrix, 1., 0., 0., inverse)), patch(
                        'fibernet.sim.tet4_modal.eigsh', side_effect=take_inverse):
                    with self.assertRaisesRegex(ValueError, message):
                        solve_modal_tet4(b, fixed_dofs_by_id=fixed,
                                         density_kg_per_m3_by_material=density, solver='amg-cg')
