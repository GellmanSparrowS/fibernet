# SPDX-License-Identifier: MIT
"""Synthetic analytical and finite-geometry checks of the qualified API."""
import importlib.util
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import PeriodicFrameResponse, solve_periodic_frame_response

BASE = 2**54
CELL = np.array([[1., .32, .1], [.18, 1.12, .21], [.21, -.15, .86]]) * .001
RADIUS = 1.5e-5
MODULUS = 2e8


def loops(scale=1., reverse=False):
    coords = [np.zeros(3), CELL[:, 0]/3, CELL[:, 0]*2/3,
              CELL[:, 1]/3, CELL[:, 1]*2/3]
    ends = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]
    images = [(0, 0, 0)]*2 + [(1, 0, 0)] + [(0, 0, 0)]*2 + [(0, 1, 0)]
    nodes = [dict(id=BASE+k, position=(x*scale).tolist()) for k, x in enumerate(coords)]
    edges = []
    shifts = {}
    for n, ((a, b), img) in enumerate(zip(ends, images)):
        eid = BASE+20+n
        if reverse:
            a, b, img = b, a, tuple(-v for v in img)
        shifts[eid] = img
        edges.append(dict(id=eid, node_i=BASE+a, node_j=BASE+b, radius=RADIUS*scale))
    if reverse:
        edges.reverse()
        nodes.reverse()
    g = StructureGraph.from_dict(dict(dimension=3, nodes=nodes, edges=edges))
    return g, shifts


def run(graph, shifts, F, cell=CELL, unit="m", steps=8):
    return solve_periodic_frame_response(
        graph, cell, shifts, F, length_unit=unit, subdivisions=2, load_steps=steps,
        material_override=Material(youngs_modulus=MODULUS, poissons_ratio=.3),
    )


class OptionalBackend(unittest.TestCase):
    def test_missing_and_wrong_native_backend(self):
        graph, shifts = loops()
        wrong = ModuleType("exudyn")
        wrong.__version__ = "0.0"
        for module, message in [(None, "optional exudyn"), (wrong, "1.14.6")]:
            with patch.dict(sys.modules, {"exudyn": module}):
                with self.assertRaisesRegex(ImportError, message):
                    run(graph, shifts, np.eye(3))


@unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional Exudyn backend")
class NativePeriodicResponse(unittest.TestCase):
    def test_analytical_rank_two_and_immutable_pose(self):
        g, sh = loops()
        eps = .006
        F = (1+eps)*np.eye(3)
        out = run(g, sh, F)
        self.assertIsInstance(out, PeriodicFrameResponse)
        self.assertEqual(out.node_ids, tuple(BASE+i for i in range(5)))
        EAs = MODULUS*np.pi*RADIUS**2
        ref_lengths = np.linalg.norm(CELL[:, :2], axis=0)
        d = CELL[:, :2]/ref_lengths
        U = .5*EAs*eps**2*sum(ref_lengths)
        P = (d*ref_lengths)@d.T*(EAs*eps/np.linalg.det(CELL))
        self.assertAlmostEqual(out.strain_energy_J/U, 1., delta=3e-8)
        np.testing.assert_allclose(out.first_piola_Pa, P, atol=1e-7, rtol=3e-8)
        self.assertLess(np.linalg.norm(out.first_piola_Pa@np.cross(d[:, 0], d[:, 1])), 1e-7)
        self.assertLess(out.macro_work_error_J/U, 1e-7)
        self.assertLess(out.periodic_translation_error_m, 1e-15)
        self.assertLess(out.periodic_rotation_error, 1e-11)
        self.assertEqual(out.accepted_steps, 8)
        for k, e in g.edges.items():
            geo = out.edge_geometry[k]
            p = out.node_positions_relative_m
            x = geo.centerline_nodes_relative_m
            np.testing.assert_allclose(x[0], p[e.node_i-BASE], atol=2e-15)
            np.testing.assert_allclose(x[-1], p[e.node_j-BASE]+out.deformed_cell_m@sh[k], atol=2e-15)
            R = geo.station_director_matrices
            np.testing.assert_allclose(np.linalg.det(R), np.ones(len(x)), atol=1e-12)
            self.assertAlmostEqual(geo.deformed_segment_arc_lengths_m.sum() /
                                   geo.initial_segment_arc_lengths_m.sum(), 1+eps, delta=1e-9)
            for arr in (x, R, out.node_rotation_matrices, out.first_piola_Pa):
                with self.assertRaises(ValueError):
                    arr.setflags(write=True)
        with self.assertRaises(TypeError):
            out.edge_geometry[BASE] = None

    def test_objectivity_reversal_units_and_energy_derivative(self):
        g, sh = loops()
        F = np.eye(3)+np.array([[.013, .004, 0], [.003, -.008, 0], [0, 0, .002]])
        p = run(g, sh, F)
        Q = Rotation.from_rotvec([.04, -.06, .035]).as_matrix()
        b = run(g, sh, Q@F)
        np.testing.assert_allclose(b.node_rotation_matrices, Q@p.node_rotation_matrices, atol=2e-8)
        n = p.node_positions_relative_m
        y = b.node_positions_relative_m
        np.testing.assert_allclose(y-y[0], (n-n[0])@Q.T, atol=2e-11)
        np.testing.assert_allclose(b.first_piola_Pa, Q@p.first_piola_Pa, rtol=1e-7, atol=5e-6)
        g2, s2 = loops(scale=1000., reverse=True)
        c = run(g2, s2, F, cell=CELL*1000., unit="mm")
        self.assertAlmostEqual(c.strain_energy_J/p.strain_energy_J, 1., delta=2e-8)
        np.testing.assert_allclose(c.first_piola_Pa, p.first_piola_Pa, rtol=1e-7, atol=5e-6)
        H = np.diag([1., 0., 0.]); h = 1e-6
        du = (run(g, sh, F+h*H).strain_energy_J-run(g, sh, F-h*H).strain_energy_J)/(2*h)
        analytic = p.reference_volume_m3*p.first_piola_Pa[0, 0]
        self.assertAlmostEqual(du/analytic, 1., delta=2e-7)

    def test_invalid_periodic_inputs(self):
        g, sh = loops()
        first = next(iter(sh))
        matrices = [
            np.eye(3).astype(str), np.eye(3, dtype=bool), np.full((3, 3), np.inf),
            np.ma.array(np.eye(3), mask=False),
            [[1., False, 0.], [0., 1., 0.], [0., 0., 1.]],
            [np.ma.array([1., 0., 0.], mask=[1, 0, 0]), [0., 1., 0.], [0., 0., 1.]],
        ]
        for value in matrices:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite real|masked"):
                    run(g, sh, value)
                with self.assertRaisesRegex(ValueError, "finite real|masked"):
                    run(g, sh, np.eye(3), cell=value)
        for shift, msg in [
            ({k: (x,0,0) for k,(x,y,z) in sh.items()}, "rank"),
            ({**sh, first:(np.int64(-2**63),0,0)}, "integer"),
            ({**sh, first:np.ma.array([0,0,0])}, "integer"),
            ({**sh, first:(0.,0,0)}, "integer"),
            ({**sh, BASE-1:(0,0,0)}, "stable"),
        ]:
            with self.subTest(message=msg):
                with self.assertRaisesRegex(ValueError, msg):
                    run(g, shift, np.eye(3))
        with self.assertRaisesRegex(ValueError, "near-identity"):
            run(g, sh, np.diag([1.21, 1., 1.]))
        with self.assertRaisesRegex(ValueError, "lattice"):
            run(g, sh, np.diag([1., 1., 1.]), cell=-CELL)
