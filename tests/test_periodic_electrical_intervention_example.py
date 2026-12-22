"""Independent analytic and direct controls for the source example."""

from itertools import combinations
import unittest

import numpy as np

from examples.periodic_electrical_intervention import (
    _bridge_case,
    _case,
    _DeletionScreen,
    _mesh_case,
)


class PeriodicElectricalIntervention(unittest.TestCase):
    field = np.array([1800.0, -900.0, 1200.0])

    def test_four_node_bridge_and_winding_loss(self):
        screen = _DeletionScreen(*_bridge_case(), self.field)
        a, b, x, bridge, _, _ = screen.ids
        base = np.diag([4 / 3, 2.0, 0.0])
        np.testing.assert_allclose(screen.base.lattice_conductance_S, base, atol=2e-14)
        for deleted, expected, rank, fallback in (
            ((a,), [2 / 3, 2.0, 0], 2, False),
            ((bridge,), [4 / 3, 2.0, 0], 2, True),
            ((x,), [0, 2.0, 0], 1, True),
            ((a, b), [0, 2.0, 0], 1, True),
        ):
            with self.subTest(deleted=deleted):
                C, actual_rank, used_direct = screen.evaluate(deleted)
                np.testing.assert_allclose(C, np.diag(expected), atol=2e-14)
                self.assertEqual((actual_rank, used_direct), (rank, fallback))
        power_spatial = (
            np.linalg.det(screen.cell_m)
            * (self.field @ screen.base.conductivity_S_per_m @ self.field)
        )
        self.assertAlmostEqual(screen.power(base), power_spatial)
        self.assertNotAlmostEqual(screen.power(base), base[0, 0])

    def test_deletion_requires_exact_stable_ids(self):
        screen = _DeletionScreen(*_bridge_case(), self.field)
        a, b = screen.ids[:2]
        self.assertEqual(int(float(b)), a)  # Float b would target a different existing edge.
        for method in (screen.evaluate, screen.direct):
            for invalid in ((float(b),), (float(a),), (True,), (np.bool_(True),),
                            (a, np.int64(a)), (b + 100,), (), (a, b, screen.ids[2])):
                with self.subTest(method=method.__name__, invalid=invalid):
                    with self.assertRaises(ValueError):
                        method(invalid)
            np.testing.assert_allclose(method((np.int64(b),))[0], method((b,))[0], atol=0.0)

    def test_near_cut_and_unqualified_surviving_direction(self):
        case = _case(
            [(0, 1)] * 3 + [(1, 2)] * 2 + [(2, 3)] * 2,
            [(0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0)],
            [1.0, 1.0, 1.0, 1.0, 2e-6, 1.0, 1.0],
            [[0.1, 0.2, 0.3], [0.4, 0.2, 0.3], [0.5, 0.4, 0.3], [0.7, 0.5, 0.3]],
        )
        screen = _DeletionScreen(*case, self.field)
        self.assertIsNotNone(screen.Q)
        C, rank, fallback = screen.evaluate((screen.ids[3],))
        self.assertEqual((rank, fallback), (2, True))
        np.testing.assert_allclose(C, np.diag([2 / 3, 0.5, 0]), atol=2e-14)

        case = _case(
            [(0, 1)] * 4,
            [(0, 0, 0), (100_000, 0, 0), (0, 100_000, 0), (0, 1, 0)],
            [1.0, 1.0, 1.0, 1.0],
            [[0.1, 0.2, 0.3], [0.4, 0.2, 0.3]],
        )
        # The rank stays two, but the remaining y mode is too weak to
        # qualify. Do not turn a public solver error into a screening result.
        screen = _DeletionScreen(*case, self.field)
        self.assertIsNotNone(screen.Q)
        with self.assertRaisesRegex(ValueError, "directional periodic conductance"):
            screen.evaluate((screen.ids[2],))

    def test_interacting_multi_path_direct_tensor(self):
        screen = _DeletionScreen(*_mesh_case(), self.field)
        baseline = screen.base.lattice_conductance_S
        singles, extra = {}, []
        for k in screen.ids[:8]:
            C, rank, fallback = screen.evaluate((k,))
            self.assertEqual((rank, fallback), (3, False))
            np.testing.assert_allclose(C, screen.direct((k,))[0], rtol=1e-11, atol=1e-12)
            singles[k] = screen.power(baseline - C)
        for i, j in combinations(singles, 2):
            C, rank, fallback = screen.evaluate((i, j))
            direct, direct_rank = screen.direct((i, j))
            self.assertEqual((rank, direct_rank, fallback), (3, 3, False))
            np.testing.assert_allclose(C, direct, rtol=1e-11, atol=1e-12)
            self.assertGreaterEqual(screen.power(baseline - C), -1e-11)
            extra.append(screen.power(baseline - C) - singles[i] - singles[j])
        self.assertGreater(max(extra), 0.05)
