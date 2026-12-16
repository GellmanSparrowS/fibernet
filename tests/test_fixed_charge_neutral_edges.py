import numpy as np
import pytest

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.electrostatics import (
    GroundedPlanarCollector,
    PrescribedChargeSheet,
    evaluate_electrostatic_loads,
)


def _network():
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    nodes = [graph.add_node((j * 4e-6, 0.0, 40e-6)) for j in range(161)]
    edges = [graph.add_edge(a, b, radius=1e-6) for a, b in zip(nodes[:-1], nodes[1:])]
    return graph, edges


@pytest.mark.parametrize(
    "collector",
    (
        None,
        GroundedPlanarCollector(),
        PrescribedChargeSheet(0.001, 0.001, -1e-8),
    ),
)
def test_neutral_edges_do_not_consume_electrostatic_limit(collector):
    graph, edges = _network()
    charged = {edges[0]: 1e-15, edges[-1]: -2e-15}
    owners = {eid: index for index, eid in enumerate(edges)}
    sparse = evaluate_electrostatic_loads(
        graph,
        charged,
        {eid: owners[eid] for eid in charged},
        length_unit="m",
        collector=collector,
    )
    dense = evaluate_electrostatic_loads(
        graph,
        dict.fromkeys(edges, -0.0) | charged,
        owners,
        length_unit="m",
        collector=collector,
    )
    assert sparse.node_ids == dense.node_ids == tuple(sorted(graph.nodes))
    assert sparse.potential_J == dense.potential_J
    np.testing.assert_array_equal(sparse.forces_N, dense.forces_N)
    np.testing.assert_array_equal(
        sparse.collector_reaction_N, dense.collector_reaction_N
    )
    assert np.count_nonzero(dense.forces_N) > 0
    assert np.count_nonzero(dense.forces_N[2:-2]) == 0


def test_active_limit_and_neutral_validation_remain():
    graph, edges = _network()
    owners = dict.fromkeys(edges, 0)
    active = dict.fromkeys(edges[:129], 1e-15)
    with pytest.raises(ValueError, match="at most 128 nonzero-charge edges"):
        evaluate_electrostatic_loads(
            graph,
            dict.fromkeys(edges, 0.0) | active,
            owners,
            length_unit="m",
        )

    neutral = dict.fromkeys(edges, 0.0)
    unknown = max(edges) + 1
    with pytest.raises(ValueError, match="same known edges"):
        evaluate_electrostatic_loads(
            graph, neutral | {unknown: 0.0}, owners | {unknown: 0}, length_unit="m"
        )

    graph.edges[edges[10]].radius = 0.0
    with pytest.raises(ValueError, match="radius"):
        evaluate_electrostatic_loads(graph, neutral, owners, length_unit="m")
