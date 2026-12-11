"""Native VTK comparison for StructureGraph studio presentation."""
import importlib.util
import os
import unittest

import numpy as np

import fibernet as fn
from fibernet.gen.standard_lattice import octet_fcc_v1


@unittest.skipUnless(importlib.util.find_spec("pyvista") and os.environ.get("FIBERNET_REQUIRE_NATIVE_VIZ") == "1",
                     "native VTK studio checks are opt-in")
class NativeStudioTests(unittest.TestCase):
    def setUp(self):
        self.graph = octet_fcc_v1(
            a=.01, grid=(2, 2, 2), radius=.00025, material=fn.Material(youngs_modulus=1e9)
        )
        self.camera = [(0.07, 0.055, 0.048), (0.01, 0.01, 0.01), (0., 0., 1.)]

    def render(self, **options):
        p = fn.render_structure_graph_3d(
            self.graph, camera_position=self.camera, show_nodes=False,
            off_screen=True, window_size=(320, 200), **options,
        )
        self.addCleanup(p.close)
        return p

    def meshes(self, p):
        result = [(np.asarray(a.mapper.dataset.points).copy(), tuple(a.prop.color), a.prop.opacity)
                  for a in p.renderer.actors.values() if hasattr(a, "mapper") and hasattr(a, "prop")]
        self.assertEqual(len(result), self.graph.num_edges)
        return result

    def test_studio_gradients_preserve_geometry_and_legacy_color(self):
        old, studio = self.render(background="white"), self.render()
        im = np.asarray(studio.screenshot(return_img=True))
        white = np.asarray(old.screenshot(return_img=True))
        self.assertEqual((len(im), len(im[0])), (200, 320))
        self.assertGreater(int(im[0, -1, 2]) - int(im[-1, -1, 2]), 12)
        self.assertTrue(np.all(white[[0, -1], -1, :3] == 255))
        for (before, color, opacity), (after, studio_color, studio_opacity) in zip(self.meshes(old), self.meshes(studio)):
            np.testing.assert_array_equal(before, after)
            self.assertEqual(tuple(round(c * 255) for c in color[:3]), (70, 130, 180))
            self.assertEqual(tuple(round(c * 255) for c in studio_color[:3]), (139, 209, 232))
            self.assertEqual(color[3:], studio_color[3:])
            self.assertEqual(opacity, studio_opacity)

    def test_native_stress_colors_and_geometry_match_explicit_white(self):
        result = fn.simulate(self.graph, backend="fem", nonlinear=False, length_unit="m",
                             stretch_ratio=1.01, material_mode="graph")
        self.assertGreater(result.energy, 0)
        old = self.render(background="white", color_by="stress", sim_result=result)
        studio = self.render(color_by="stress", sim_result=result)
        force_map = fn.render_stress_pyvista(self.graph, result, window_size=(320, 200))
        self.addCleanup(force_map.close)
        pale_image = np.asarray(force_map.screenshot(return_img=True))
        dark_image = np.asarray(studio.screenshot(return_img=True))
        self.assertGreater(int(pale_image[0, -1, 0]), 235)
        self.assertGreater(int(pale_image[-1, -1, 0]), 205)
        self.assertGreater(int(pale_image[0, -1, 0]) - int(pale_image[-1, -1, 0]), 15)
        self.assertLess(int(dark_image[0, -1, 0]), 70)
        base, candidate = self.meshes(old), self.meshes(studio)
        self.assertGreater(len({x[1] for x in base}), 2)
        for (before, color, opacity), (after, studio_color, studio_opacity) in zip(base, candidate):
            np.testing.assert_array_equal(before, after)
            self.assertEqual(color, studio_color)
            self.assertEqual(opacity, studio_opacity)


if __name__ == "__main__":
    unittest.main()
