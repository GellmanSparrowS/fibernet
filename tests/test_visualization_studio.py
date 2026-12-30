from io import BytesIO
import tempfile
from xml.etree import ElementTree
import unittest
from pathlib import Path
import numpy as np

try:
    import matplotlib
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image
except ImportError as exc:
    raise unittest.SkipTest("Matplotlib and Pillow are required for rendering") from exc

import fibernet as fn

class StudioTests(unittest.TestCase):
    def setUp(self):
        self.net = fn.gen.lattice_3d(topology="octet", legacy_geometry=True, grid_size=(3, 2, 2), radius=.10)

    def tearDown(self):
        plt.close("all")

    def test_default_preserves_geometry_and_camera_depth_changes(self):
        original = [f.centerline.copy() for f in self.net.fibers]
        backend = matplotlib.get_backend()
        fig, ax = fn.viz.plot_3d(self.net, figsize=(8, 4.5), color="#ff8888",
                                  elevation=23, azimuth=-48)
        self.assertEqual(matplotlib.get_backend(), backend)
        self.assertEqual(len(fig.axes), 1)
        FigureCanvasAgg(fig)
        fig.canvas.draw()
        colors_before = ax.collections[0].get_colors().copy()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        self.assertGreater(np.ptp(rgba[0, :, 2]), 4)
        self.assertTrue(np.ptp(colors_before[:, 3]) > 0.1)
        np.testing.assert_allclose(colors_before[:, :3], np.tile([1, 136/255, 136/255], (len(colors_before), 1)))
        self.assertEqual((ax.elev, ax.azim), (23, -48))
        spans = np.array([np.ptp(getattr(ax, f"get_{a}lim3d")()) for a in "xyz"])
        aspects = ax.get_box_aspect()
        np.testing.assert_allclose(spans / spans.max(), aspects / aspects.max())
        ax.view_init(elev=23, azim=115)
        fig.canvas.draw()
        self.assertFalse(np.allclose(colors_before[:, 3], ax.collections[0].get_colors()[:, 3]))
        for actual, expected in zip(self.net.fibers, original):
            np.testing.assert_array_equal(actual.centerline, expected)

    def test_publication_and_old_theme_have_labeled_axes(self):
        for theme in ("light", "publication", "dark", "blueprint"):
            fig, ax = fn.viz.plot_3d(self.net, theme=theme)
            self.assertEqual((ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()), ("X", "Y", "Z"))
            self.assertEqual(len(ax.lines), self.net.num_fibers)
            self.assertFalse(any(a.get_gid() == "fibernet-studio-backdrop" for a in fig.artists))

    def test_empty_planar_thin_and_equal_camera_depth(self):
        from fibernet.core.fiber import Fiber
        from fibernet.core.network import FiberNetwork

        empty = FiberNetwork(dimension=3)
        fig, ax = fn.viz.plot_3d(empty)
        FigureCanvasAgg(fig).draw()
        self.assertFalse(ax.collections)
        self.assertTrue(np.isfinite(ax.get_box_aspect()).all())
        for thickness in (0., 1e-12):
            with self.subTest(thickness=thickness):
                net = FiberNetwork(dimension=3)
                net.add_fiber(Fiber(np.array([[-2., 0., 0.], [2., 0., thickness]]), radius=.1))
                net.add_fiber(Fiber(np.array([[-1., 1., thickness], [1., -1., 0.]]), radius=.2))
                fig, ax = fn.viz.plot_3d(net, alpha=.6)
                FigureCanvasAgg(fig).draw()
                self.assertTrue(np.isfinite(ax.get_box_aspect()).all())
                np.testing.assert_allclose(ax.collections[0].get_colors()[:, 3], .6)

    def test_opaque_and_transparent_svg_keep_vector_fibers(self):
        svg = "{http://www.w3.org/2000/svg}"
        for theme, expected_images in (("studio", 1), ("publication", 0), ("light", 0)):
            for transparent in (False, True):
                with self.subTest(theme=theme, transparent=transparent):
                    fig, _ = fn.viz.plot_3d(self.net, theme=theme)
                    buffer = BytesIO()
                    fig.savefig(buffer, format="svg", transparent=transparent)
                    root = ElementTree.fromstring(buffer.getvalue())
                    self.assertEqual(len(root.findall(f".//{svg}image")), 0 if transparent else expected_images)
                    self.assertGreaterEqual(len(root.findall(f".//{svg}path")), self.net.num_fibers)

    def test_transparent_png_export(self):
        fig, ax = fn.viz.plot_3d(self.net, figsize=(4, 3))
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "output.png"
            fn.viz.save_figure(fig, file, dpi=80, transparent=True)
            with Image.open(file) as data:
                self.assertEqual(data.getpixel((0, 0))[3], 0)
                self.assertGreater(np.array(data)[:, :, 3].max(), 100)
            self.assertTrue(next(a for a in fig.artists if a.get_gid() == "fibernet-studio-backdrop").get_visible())
            fig.savefig(file, dpi=80, transparent=True)
            with Image.open(file) as data:
                self.assertEqual(data.getpixel((0, 0))[3], 0)

if __name__ == "__main__":
    unittest.main()
