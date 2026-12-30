"""Tortuosity is a dimensionless shortest physical chord path ratio."""
import numpy as np
import networkx as nx
import pytest
from fibernet.analysis.graph_features_3d import GraphFeatureExtractor3D

@pytest.mark.parametrize('scale',[1e-6,1.,1e3])
def test_nonuniform_l_shape_all_pairs_independent(scale):
    g=nx.Graph()
    for i,p in enumerate([[0,0,0],[2,0,0],[2,1,0]]):
        g.add_node(i,pos=tuple(np.asarray(p)*scale))
    # Deliberately stale stored weights: geometry, not user metadata, owns the ratio.
    g.add_edge(0,1,length=1);g.add_edge(1,2,length=100)
    before=dict(g[0][1])
    f=GraphFeatureExtractor3D().extract(g)
    expected=np.array([1,1,3/np.sqrt(5)])
    assert f['mean_tortuosity_3d']==pytest.approx(expected.mean(),rel=1e-12)
    assert f['max_tortuosity_3d']==pytest.approx(expected.max(),rel=1e-12)
    assert f['std_tortuosity_3d']==pytest.approx(expected.std(),rel=1e-12)
    assert g[0][1]==before

def test_disconnected_straight_components_use_actual_connected_pairs():
    g=nx.Graph()
    for i,p in enumerate([[0,0,0],[5,0,0],[100,0,0],[101,0,0]]):
        g.add_node(i,pos=p)
    g.add_edges_from([(0,1),(2,3)])
    f=GraphFeatureExtractor3D().extract(g)
    assert f['mean_tortuosity_3d']==1.0
    assert f['max_tortuosity_3d']==1.0
    assert f['std_tortuosity_3d']==0.0
