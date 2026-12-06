"""Optional event-pre geometry from the actual three-dimensional fracture API."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fibernet import Material, StructureGraph
from fibernet.sim.fracture import FractureConfig, FractureSolver


class FracturePreBreakPositions(unittest.TestCase):
    def make_solver(self, **config_changes):
        graph = StructureGraph(dimension=3)
        material = Material(youngs_modulus=1e9, poissons_ratio=.3)
        def rod(y, z):
            ids = tuple(graph.add_node((x, y, z), merge=False) for x in (0., .001))
            edge = graph.add_edge(*ids, radius=.00005, material=material)
            return (*ids, edge)

        rods = [rod(0., 0.), rod(.001, .002), rod(.004, .003)]
        free = rod(.002, .005)
        config = replace(FractureConfig(
            1e9, .3, 1e6, 1e6, axis=0, maximum_displacement_m=3e-6),
            **config_changes)
        solver = FractureSolver(graph, config, fixed_nodes=[a for a, _, _ in rods],
                                loaded_nodes=[b for _, b, _ in rods], length_unit='m')
        return solver, rods, free

    def test_exact_pre_equilibrium_and_legacy_shape(self):
        solver, rods, free = self.make_solver()
        plain = solver.run()
        opted = solver.run(capture_pre_break_positions=True)
        pre = [obs for obs in opted.observations if obs['phase'] == 'event_pre']
        self.assertEqual(len(pre), 1)
        snapshot = pre[0]
        self.assertCountEqual(snapshot['pending_failed_ids'], [edge for _, _, edge in rods])
        self.assertEqual(set(snapshot['positions_m']), {str(i) for i in solver.geometry['order']})
        self.assertGreater(snapshot['displacement_m'], 0.)
        for fixed, loaded, _ in rods:
            poses, ref = snapshot['positions_m'], solver.geometry['positions']
            self.assertEqual(poses[str(fixed)], ref[fixed])
            self.assertAlmostEqual(poses[str(loaded)][0] - ref[loaded][0],
                                   snapshot['displacement_m'], places=15)
            self.assertEqual(poses[str(loaded)][1:], ref[loaded][1:])
        for node in free[:2]:
            self.assertIsNone(snapshot['positions_m'][str(node)])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'opt.json'
            opted.save(dest)
            self.assertEqual(json.loads(dest.read_text())['observations'], opted.observations)
        for obs in opted.observations:
            self.assertEqual('positions_m' in obs, obs['phase'] == 'event_pre')
            obs.pop('positions_m', None)
        self.assertEqual(opted.data, plain.data)

    def test_validation_and_preflight_before_solve(self):
        solver, _, _ = self.make_solver()
        small, _, _ = self.make_solver(output_quota_bytes=1024)
        with patch('fibernet.sim.fracture._engine.equilibrium',
                   side_effect=AssertionError('invalid capture must fail before solving')):
            with self.assertRaisesRegex(TypeError, 'must be a bool'):
                solver.run(capture_pre_break_positions=1)
            for options in ({'checkpoint': 'unused.json'}, {'resume': True}):
                with self.subTest(options=options):
                    with self.assertRaisesRegex(ValueError, 'checkpoint or resume'):
                        solver.run(capture_pre_break_positions=True, **options)
            with self.assertRaisesRegex(MemoryError, 'capture exceeds output preflight budget'):
                small.run(capture_pre_break_positions=True)

    def test_default_same_source_checkpoint_and_resume(self):
        solver, _, _ = self.make_solver()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'checkpoint.json'
            plain = solver.run(checkpoint=str(dest))
            resumed = solver.run(checkpoint=str(dest), resume=True)
            self.assertEqual(resumed.data, plain.data)
            raw = json.loads(dest.read_text())
            for obs in raw['payload']['observations']:
                self.assertNotIn('positions_m', obs)
