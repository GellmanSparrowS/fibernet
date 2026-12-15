"""Regression for signed heat history across sequential thermal contacts."""

import numpy as np
import pytest

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.transient_thermal import solve_transient_thermal


@pytest.mark.parametrize("collector_K", [304.0, 338.0])
def test_contact_order_preserves_signed_heat_per_interface(collector_K):
    # Stable IDs deliberately exceed binary64 exact integer range.
    ids = (2**53 + 43, 2**53 + 3, 2**53 + 11)
    links = (2**53 + 85, 2**53 + 81)
    graph = StructureGraph.from_dict(
        {
            "dimension": 3,
            "tolerance": 1e-12,
            "nodes": [
                {"id": i, "position": x}
                for i, x in zip(ids, [(0, 0, 0), (1e-5, 0, 0), (0, 1e-5, 0)])
            ],
            "edges": [
                {"id": link, "node_i": ids[0], "node_j": receiver, "radius": 1e-6}
                for link, receiver in zip(links, ids[1:])
            ],
        }
    )
    capacity = 2e-11
    conductance = 8e-7
    duration = 20e-6
    times = np.linspace(0.0, duration, 401)
    initial = np.array([351.0, 304.0, collector_K])
    fraction = -0.5 * np.expm1(-2 * conductance * duration / capacity)

    def replay(order):
        state = initial.copy()
        exact = initial.copy()
        heat = np.zeros(2)
        for active in order:
            result = solve_transient_thermal(
                graph,
                dict.fromkeys(ids, capacity),
                {link: conductance if link == active else 0.0 for link in links},
                dict(zip(ids, state)),
                times,
                length_unit="m",
            )
            row = {node_id: i for i, node_id in enumerate(result.node_ids)}
            col = {edge_id: i for i, edge_id in enumerate(result.edge_ids)}
            state = result.temperature_K[-1, [row[node_id] for node_id in ids]]
            heat += (
                np.diff(result.times_s)
                @ result.edge_heat_rate_W[1:, [col[link] for link in links]]
            )
            # Exact isolated equal-capacity pair, independent of solver assembly.
            receiver = 1 + links.index(active)
            change = fraction * (exact[0] - exact[receiver])
            exact[0] -= change
            exact[receiver] += change
        np.testing.assert_allclose(state, exact, rtol=0, atol=0.03)
        np.testing.assert_allclose(
            heat, capacity * (state[1:] - initial[1:]), rtol=0, atol=1e-19
        )
        assert capacity * np.sum(state - initial) == pytest.approx(0.0, abs=1e-19)
        return state, heat

    fiber_first, q_fiber_first = replay(links)
    collector_first, q_collector_first = replay(links[::-1])
    if collector_K == initial[1]:
        assert fiber_first[0] == pytest.approx(collector_first[0], abs=1e-10)
        np.testing.assert_allclose(
            q_fiber_first, q_collector_first[::-1], rtol=0, atol=1e-19
        )
        assert q_fiber_first[0] > q_fiber_first[1]
    else:
        # After cooling against the fiber, the incoming node gains heat from the collector.
        assert q_fiber_first[1] < 0.0 < q_collector_first[1]
        assert fiber_first[0] - collector_first[0] == pytest.approx(
            fraction**2 * (collector_K - initial[1]), abs=0.03
        )
