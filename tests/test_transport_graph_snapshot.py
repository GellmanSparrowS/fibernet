"""The compact transport snapshot is fresh and preserves scalar admission."""
import unittest
from unittest.mock import patch

import numpy as np

from fibernet import StructureGraph
from fibernet.sim import _transport_graph as admission
from fibernet.sim.linear_transport import solve_linear_transport


_BASE = 2**54 + 7


def _graph():
    a = _BASE
    return StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [{"id": a+i, "position": p} for i, p in enumerate(
            ([0., 0., 0.], [1., 1., 0.], [2., 0., 1.]))],
        "edges": [{"id": a+13, "node_i": a, "node_j": a+1, "radius": .1},
                  {"id": a+11, "node_i": a+1, "node_j": a+2, "radius": .1}],
    })


class SnapshotTest(unittest.TestCase):
    def test_fresh_exact_owner_outputs(self):
        g = _graph()
        # Reject an accidentally unexercised fast path.
        with patch.object(admission, "_transport_graph_snapshot_scalar",
                          side_effect=AssertionError("unexpected scalar fallback")):
            before = admission.transport_graph_snapshot(g)
        with patch("fibernet.sim.linear_transport.transport_graph_snapshot",
                   admission._transport_graph_snapshot_scalar):
            slow = solve_linear_transport(g, dict.fromkeys(g.edges, 1.),
                                          {_BASE: 0., _BASE+2: 1.}, length_unit="m")
        fast = solve_linear_transport(g, dict.fromkeys(g.edges, 1.),
                                      {_BASE: 0., _BASE+2: 1.}, length_unit="m")
        for attr in ("voltage_V", "current_A", "edge_power_W", "node_injection_A"):
            np.testing.assert_array_equal(getattr(fast, attr), getattr(slow, attr))
        old_hash = g.fingerprint()
        g.nodes[_BASE].position[0] += 1e-12
        moved = g.edges.pop(_BASE+13)
        g.edges[moved.edge_id] = moved
        self.assertEqual(old_hash, g.fingerprint())
        after = admission.transport_graph_snapshot(g)
        self.assertEqual(before[2][0, 0], 0.)
        self.assertEqual(after[2][0, 0], 1e-12)
        self.assertEqual(after[1], [_BASE+11, _BASE+13])

    def test_fallback_types_and_precedence(self):
        class ArraySubclass(np.ndarray):
            pass

        a = _BASE
        g = _graph()
        node = g.nodes[a]
        plain = node.position
        scalar = admission._transport_graph_snapshot_scalar
        for value in (plain.view(ArraySubclass), tuple(plain), plain.astype(np.float32),
                      plain.astype(">f8"), np.array([1, 2, 3], dtype=np.int64)):
            node.position = value
            with patch.object(admission, "_transport_graph_snapshot_scalar",
                              wraps=scalar) as fallback:
                actual = admission.transport_graph_snapshot(g)
                fallback.assert_called_once_with(g)
            expected = scalar(g)
            self.assertEqual((actual[0], actual[1], actual[3]),
                             (expected[0], expected[1], expected[3]))
            np.testing.assert_array_equal(actual[2], expected[2])

        node.position = plain
        node.node_id = np.int64(a)
        with patch.object(admission, "_transport_graph_snapshot_scalar",
                          wraps=scalar) as fallback:
            admission.transport_graph_snapshot(g)
            fallback.assert_called_once_with(g)
        node.node_id = a

        g.edges[a+13].edge_id = a+12
        for value in (np.ma.array(plain, mask=False), (True, 0., 0.),
                      np.array([float("inf"), 0., 0.]), np.array([1j, 0., 0.])):
            node.position = value
            with self.assertRaises(ValueError) as original:
                scalar(g)
            with self.assertRaises(ValueError) as candidate:
                admission.transport_graph_snapshot(g)
            self.assertEqual(str(candidate.exception), str(original.exception))
        node.position = plain
        with self.assertRaisesRegex(ValueError, "edge record ID"):
            admission.transport_graph_snapshot(g)

    def test_custom_live_mappings_defer(self):
        from collections import UserDict

        class UnexpectedMembership(dict):
            def __contains__(self, key):
                return False

        scalar = admission._transport_graph_snapshot_scalar
        for attr in ("_nodes", "_edges"):
            for kind in (UnexpectedMembership, UserDict):
                g = _graph()
                setattr(g, attr, kind(getattr(g, attr)))
                expected = scalar(g)
                with patch.object(admission, "_transport_graph_snapshot_scalar",
                                  wraps=scalar) as fallback:
                    actual = admission.transport_graph_snapshot(g)
                    fallback.assert_called_once_with(g)
                self.assertEqual((actual[0], actual[1], actual[3]),
                                 (expected[0], expected[1], expected[3]))
                np.testing.assert_array_equal(actual[2], expected[2])

    def test_later_missing_payload_keeps_first_scalar_error(self):
        g = _graph()
        g.nodes[_BASE].position[0] = float("inf")
        del g.nodes[_BASE+1].position
        with self.assertRaises(ValueError) as original:
            admission._transport_graph_snapshot_scalar(g)
        with self.assertRaises(ValueError) as candidate:
            admission.transport_graph_snapshot(g)
        self.assertEqual(str(candidate.exception), str(original.exception))
