"""Preserve programmatic graph construction without weakening JSON family checks."""
import json

import pytest
from fibernet import StructureGraph
from fibernet.api import load


def test_programmatic_node_only_construction_and_later_edges(tmp_path):
    ids = [2**54 + 3, 2**54 + 7]
    record = {'dimension': 3, 'nodes': [
        {'id': ids[0], 'position': [0, 0, 0]},
        {'id': ids[1], 'position': [1, 0, 0]},
    ]}
    graph = StructureGraph.from_dict(record)
    assert list(graph.nodes) == ids
    assert graph.num_edges == 0
    graph.add_edge(*ids)
    path = tmp_path/'complete.json'
    graph.save_json(path)
    assert StructureGraph.load_json(path).to_dict() == graph.to_dict()
    path.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(ValueError, match='nodes and edges'):
        StructureGraph.load_json(path)
    with pytest.raises(ValueError, match='nodes and edges'):
        load(path)


def test_generator_ingestion_is_single_pass_and_incremental(monkeypatch):
    ids = [2**54 + 11, 2**54 + 23, 2**54 + 37]
    edge_ids = [2**55 + 5, 2**55 + 19]
    node_seen = []
    edge_seen = []
    add_node, add_edge = StructureGraph.add_node, StructureGraph.add_edge

    def tracked_node(self, *args, **kwargs):
        result = add_node(self, *args, **kwargs)
        node_seen.append(result)
        return result

    def tracked_edge(self, *args, **kwargs):
        result = add_edge(self, *args, **kwargs)
        edge_seen.append(result)
        return result

    monkeypatch.setattr(StructureGraph, 'add_node', tracked_node)
    monkeypatch.setattr(StructureGraph, 'add_edge', tracked_edge)

    def nodes():
        for row, nid in enumerate(ids):
            assert node_seen == ids[:row]
            yield {'id': nid, 'position': [float(row), 0.]}

    def edges():
        for row, eid in enumerate(edge_ids):
            assert node_seen == ids
            assert edge_seen == edge_ids[:row]
            yield {'id': eid, 'node_i': ids[row], 'node_j': ids[row+1]}

    graph = StructureGraph.from_dict({'nodes': nodes(), 'edges': edges()})
    assert list(graph.nodes) == ids
    assert list(graph.edges) == edge_ids
    assert graph.to_dict()['next_node_id'] == ids[-1] + 1
    assert graph.to_dict()['next_edge_id'] == edge_ids[-1] + 1


@pytest.mark.parametrize('record', [
    {'mode':'fem_beam_frame', 'energy':1., 'n_nodes':2, 'n_edges':1},
    {'schema':'fibernet-linear-conductance-v1', 'conductance':2.},
    {'network':{'generator':'random_straight_2d'}},
    {'edges': []}, {}, {'nodes':None}, {'nodes':{}}, {'nodes':""},
    {'nodes':[], 'edges':{}}, {'nodes':[], 'edges':None},
    {'nodes':[], 'edges':[], 'fibers':[]},
])
def test_invalid_programmatic_graph_envelopes(record):
    with pytest.raises(ValueError):
        StructureGraph.from_dict(record)


def test_explicit_empty_graph_remains_valid(tmp_path):
    path = tmp_path/'empty.json'
    assert StructureGraph.from_dict({'nodes':[]}).num_nodes == 0
    path.write_text('{"nodes":[],"edges":[]}', encoding='utf-8')
    assert StructureGraph.load_json(path).num_edges == 0
    assert load(path).num_nodes == 0
