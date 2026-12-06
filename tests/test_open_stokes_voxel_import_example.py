"""Provider-free voxel domain, geometry and admission contracts."""
from collections import Counter
from itertools import combinations
import json
import subprocess
import sys
import unittest

import numpy as np

from examples.open_stokes_voxel_import import _closed_boundary, prepare_voxel_duct


class OpenStokesVoxelImport(unittest.TestCase):
    def test_anisotropic_duct_and_cyclic_axes(self):
        pore = np.ones((4, 2, 2), dtype=bool)
        pitch = (2.e-6, 3.e-6, 5.e-6)
        bundle, out = prepare_voxel_duct(pore, pitch_m=pitch, flow_axis=0)
        self.assertEqual((out['nodes'], out['tetrahedra']), (45, 96))
        self.assertEqual((out['inlet_triangles'], out['outlet_triangles']), (8, 8))
        self.assertEqual(bundle.length_unit, 'm')
        points = bundle.points * 1e6
        tets = bundle.tetrahedra
        determinants = np.linalg.det(points[tets[:, 1:]] - points[tets[:, :1]])
        np.testing.assert_allclose(determinants, 30.)
        self.assertAlmostEqual(determinants.sum() / 6., 480.)
        self.assertAlmostEqual(out['pore_volume_m3'] * 1e18, 480.)
        self.assertAlmostEqual(out['inlet_area_m2'] * 1e12, 60.)
        self.assertAlmostEqual(out['outlet_area_m2'] * 1e12, 60.)
        face_count = Counter(face for t in tets for face in combinations(sorted(t), 3))
        self.assertEqual(set(face_count.values()), {1, 2})
        wall_area = 0.
        for face, count in face_count.items():
            tri = points[list(face)]
            x = tri[:, 0]
            if count == 1 and not (np.all(x == 0) or np.all(x == points[:, 0].max())):
                wall_area += np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) / 2.
        self.assertAlmostEqual(wall_area, 256.)
        for axis, inverse in ((1, (2, 0, 1)), (2, (1, 2, 0))):
            alt, rotated = prepare_voxel_duct(pore.transpose(inverse),
                pitch_m=tuple(pitch[i] for i in inverse), flow_axis=axis)
            self.assertEqual(rotated['solver_axes_from_array'], (axis, (axis + 1) % 3, (axis + 2) % 3))
            for name in ('points', 'tetrahedra', 'node_ids', 'cell_ids', 'material_ids'):
                np.testing.assert_array_equal(getattr(bundle, name), getattr(alt, name))

    def test_component_policy_and_original_end_planes(self):
        p = np.zeros((4, 4, 4), dtype=bool)
        p[:, 0, 0] = True
        p[0, 3, 3] = True
        p[2, 0, 1] = True  # face-attached blind branch stays
        _, out = prepare_voxel_duct(p, pitch_m=1e-5, flow_axis=0)
        self.assertEqual((out['occupied_voxels'], out['retained_voxels'],
                          out['discarded_nonspanning_voxels']), (6, 5, 1))
        p[:, 3, 3] = True
        with self.assertRaisesRegex(ValueError, 'Multiple'):
            prepare_voxel_duct(p, pitch_m=1e-5, flow_axis=0)
        for coords in (((0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 3, 0)),
                       ((0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 3, 3)),
                       ((0, 0, 0), (1, 0, 0), (2, 0, 0))):
            p.fill(False)
            for i in coords:
                p[i] = True
            with self.assertRaisesRegex(ValueError, 'No face-connected'):
                prepare_voxel_duct(p, pitch_m=1e-5, flow_axis=0)

    def test_connected_but_pinched_boundary(self):
        pore = np.ones((3, 2, 2), dtype=bool)
        pore[1] = np.eye(2, dtype=bool)
        with self.assertRaisesRegex(ValueError, 'Nonmanifold pore boundary edge'):
            prepare_voxel_duct(pore, pitch_m=1e-5, flow_axis=0)
        # Two closed surfaces meeting only at a vertex: edge incidence passes.
        faces = [f for v in ((0, 1, 2, 3), (0, 4, 5, 6)) for f in combinations(v, 3)]
        with self.assertRaisesRegex(ValueError, 'Disconnected pore boundary vertex link'):
            _closed_boundary(faces)

    def test_malformed_and_bounded(self):
        good = np.ones((4, 2, 2), dtype=bool)
        cases = [(good.astype(int), 1e-6, 0, 'bool ndarray'),
                 (good, 1e-6, True, 'flow_axis'),
                 (good, (1e-6, 1e-6, False), 0, 'positive finite'),
                 (good, float('inf'), 0, 'positive finite'),
                 (good, (1e-6, 1e-6, 0.), 0, 'positive finite'),
                 (good[:1], 1e-6, 0, 'two voxel layers'),
                 (np.broadcast_to(True, (101, 100, 100)), 1e-6, 0, 'grid exceeds'),
                 (np.ones((20, 20, 20), dtype=bool), 1e-6, 0, 'tetrahedron budget')]
        for pore, pitch, axis, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ValueError, expected):
                    prepare_voxel_duct(pore, pitch_m=pitch, flow_axis=axis)

    def test_entry_point_no_native_runtime(self):
        run = subprocess.run([sys.executable, '-B', '-m', 'examples.open_stokes_voxel_import'],
                             check=True, capture_output=True, text=True, timeout=30)
        report = json.loads(run.stdout)
        self.assertEqual(report['tetrahedra'], 96)
        self.assertNotIn('flow_m3_s', report)
