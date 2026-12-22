import math
import unittest

import numpy as np

from examples.curved_fiber_clearance import (
    _case, _classify, _first_entry, _first_entry_example, run_example,
)


def _bernstein(x):
    a = 1 - x
    return np.array([a**3, 3*a*a*x, 3*a*x*x, x**3])


def _distance_at(net, u, t):
    return np.linalg.norm(np.einsum("i,j,ijc->c", _bernstein(u), _bernstein(t), net))


class CurvedFiberClearanceTest(unittest.TestCase):
    def test_three_outcomes(self):
        cases = {item["case"]: item for item in run_example()}
        self.assertEqual({k: v["status"] for k, v in cases.items()}, {
            "curved_centerline": "witness", "within_step_crossing": "witness",
            "exact_tangency": "unresolved", "strict_clearance": "clear",
        })
        for k in ("curved_centerline", "within_step_crossing"):
            self.assertAlmostEqual(cases[k]["witness"][2], -.05)

    def test_off_midpoint_witness_across_scale_and_orientation(self):
        # z(t) = .2375 + (t - .25)^2. t=0, .5, 1 are outside support.
        net = _case((0.,)*4, (.3, 2/15, .3, .8))
        for scale in (1e-90, 1, 1e90):
            for angle in (0, math.pi/7, 2*math.pi/5):
                with self.subTest(angle=angle, scale=scale):
                    c, s = math.cos(angle), math.sin(angle)
                    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                    moved = net @ rot * scale
                    self.assertGreater(
                        min(_distance_at(moved, .5, t) for t in (0, .5, 1)), .25*scale
                    )
                    self.assertLess(_distance_at(moved, .5, .25), .25*scale)
                    self.assertEqual(_classify(moved, .25*scale, budget=0), ("unresolved", None))
                    status, witness = _classify(moved, .25*scale)
                    self.assertEqual(status, "witness")
                    u, t, gap = witness
                    self.assertLess(gap, 0)
                    self.assertAlmostEqual(
                        gap / scale, _distance_at(moved / scale, u, t) - .25, delta=3e-15
                    )

    def test_first_entry_is_not_the_later_witness(self):
        result = _first_entry_example()
        self.assertEqual(result["status"], "bracketed")
        lo, hi = result["first_entry_bracket"]
        self.assertLess(lo, .5 - math.sqrt(.05))
        self.assertGreater(hi, .5 - math.sqrt(.05))
        self.assertLessEqual(hi - lo, 2e-5)
        self.assertGreater(result["any_hit_time"], .5)

    def test_first_entry_for_moving_bowed_fiber(self):
        # x=u-.5+.13t, y=(t-.5)^2-.04+.6x², z=.024.
        # Distance is minimized at x=0 because its squared derivative
        # with respect to x² is positive throughout this trajectory.
        x = np.arange(4)[:, None] / 3 - .5
        t = np.arange(4)[None, :] / 3
        u2 = (np.arange(4) * np.maximum(0, np.arange(4) - 1))[:, None] / 6
        t2 = u2.T
        net = np.empty((4, 4, 3))
        net[:, :, 0] = x + .13*t
        net[:, :, 1] = .21 - t + t2 + .6*(u2 - x - .25 + .26*x*t + .13**2*t2)
        net[:, :, 2] = .024
        root = .5 - math.sqrt(.04 + math.sqrt(.04**2 - .024**2))
        rotation = np.array([[1, 8, 4], [8, 1, -4], [-4, 4, -7]]) / 9
        for scale in (1e-9, 1., 1e9):
            with self.subTest(scale=scale):
                status, bracket = _first_entry((net @ rotation)*scale, .04*scale)
                self.assertEqual(status, "bracketed")
                self.assertLess(bracket[0], root)
                self.assertGreater(bracket[1], root)
                self.assertLessEqual(bracket[1] - bracket[0], 2e-5)
        self.assertAlmostEqual(_distance_at(net, .5-.13*root, root), .04, delta=2e-15)

    def test_first_entry_distinguishes_initial_inside_and_no_evidence(self):
        inside = _case((0.,)*4, (0.,)*4)
        tangent = _case((0.,)*4, (.5, 1/6, 1/6, .5))
        strict = _case((1.,)*4, (0.,)*4)
        self.assertEqual(_first_entry(inside, .25), ("initial_inside", None))
        self.assertEqual(_first_entry(tangent, .25, budget=64), ("unresolved", None))
        self.assertEqual(_first_entry(strict, .25), ("clear", None))
        self.assertEqual(_first_entry(strict, .25, budget=0), ("unresolved", None))

    def test_scaling_does_not_depend_on_global_underflow_setting(self):
        net = np.zeros((4, 4, 3))
        net[:, :, 0] = 1e300
        net[:, :, 1] = 1e-300
        with np.errstate(under="raise"):
            self.assertEqual(_classify(net, 1e299), ("clear", None))
            self.assertEqual(_classify(net, 1e-300), ("clear", None))
            self.assertEqual(np.geterr()["under"], "raise")

    def test_invalid_and_degenerate_geometry(self):
        zeros = np.zeros((4, 4, 3))
        self.assertEqual(_classify(zeros, 0), ("unresolved", None))
        self.assertEqual(_classify(zeros, 1)[0], "witness")
        for net, r in ((zeros[:, :-1], 1), (zeros + np.nan, 1), (zeros, -1), (zeros, np.inf)):
            with self.assertRaises(ValueError):
                _classify(net, r)
