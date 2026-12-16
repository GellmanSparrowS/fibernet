"""Check finite-tip contact ordering and the conditional thermal branches."""

import json
import math
import subprocess
import sys
import unittest
from examples.finite_tip_contact_heat_branches import (
    _classify,
    experiment,
    path_hit,
    run_example,
)


class FiniteTipContactTest(unittest.TestCase):
    def test_tip_miss_on_finite_segment(self):
        path = [(0.0, [-43.5, 24, 5]), (1.0, [36.5, 24, 5])]
        self.assertTrue(math.isinf(path_hit(path, [0, 0, 0], [0, 20, 0], 6)))
        path[0][1][1] = path[1][1][1] = 23
        self.assertTrue(
            all((-43.5 + 80 * i / 8) ** 2 + 3**2 + 5**2 > 6**2 for i in range(9))
        )
        entry = path_hit(path, [0, 0, 0], [0, 20, 0], 6)
        self.assertAlmostEqual(entry, (43.5 - math.sqrt(2)) / 80, places=12)

    def test_admissible_error_can_exchange_actual_first_receiver(self):
        first = []
        for dy in (-0.25, 0.25):
            trail, receivers = experiment(0.4, dy)
            first.append(
                min(receivers, key=lambda i: path_hit(trail, *receivers[i], 6))
            )
        self.assertEqual(first, [2**53 + 1, 2**53 + 3])

    def test_conditional_heat_and_strict_order(self):
        uncertain, certain = run_example()
        self.assertEqual(uncertain["first_contact"], "unresolved")
        self.assertEqual(certain["first_contact"], "resolved")
        a, b = str(2**53 + 1), str(2**53 + 3)
        self.assertEqual(list(uncertain["conditional_net_heat_J"]), [a, b])
        self.assertEqual(list(certain["conditional_net_heat_J"]), [a])
        for chosen, other, difference in ((a, b, 47), (b, a, 13)):
            heat = uncertain["conditional_net_heat_J"][chosen]
            expected = -1e-11 * difference * math.expm1(-1.6)
            self.assertAlmostEqual(heat[chosen], expected, delta=6e-13)
            self.assertAlmostEqual(heat[other], 0.0, delta=1e-19)
            self.assertAlmostEqual(sum(heat.values()), 0.0, delta=1e-19)

    def test_only_guaranteed_separated_entry_resolves(self):
        inf = math.inf
        self.assertEqual(_classify({1: (0.5, inf), 2: (inf, inf)}), ("unresolved", [1]))
        self.assertEqual(_classify({1: (inf, inf), 2: (inf, inf)}), ("no_contact", []))
        self.assertEqual(
            _classify({1: (0.4, 0.5), 2: (0.5, 0.6)}), ("unresolved", [1, 2])
        )

    def test_cli_preserves_distinct_string_ids(self):
        reply = subprocess.check_output(
            [sys.executable, "-m", "examples.finite_tip_contact_heat_branches"],
            text=True,
            timeout=45,
        )
        row = json.loads(reply)[0]
        self.assertEqual(
            set(row["conditional_net_heat_J"]), {str(2**53 + 1), str(2**53 + 3)}
        )
        self.assertEqual(row["pulse_duration_s"], 20e-6)
