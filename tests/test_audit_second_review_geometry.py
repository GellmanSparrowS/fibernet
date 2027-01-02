"""Independent second-review reproductions: short weld segments and scale."""
import numpy as np
import networkx as nx
import pytest
from fibernet.core import Fiber, FiberNetwork, Crosslink
from fibernet.graph import weld_graph, from_networkx
from fibernet.sim.linear_transport import solve_linear_transport, TransportSolveError
from fibernet.analysis.graph_features_3d import GraphFeatureExtractor3D
from fibernet.core.sampled_weld_import import convert_sampled_welded_fibers as sampled

def conductor(x, tol, drop):
    g=nx.Graph()
    for i,p in enumerate([(-1.,0.),(0.,0.),(1.,0.),(x,-1.),(x,1.)]):
        g.add_node(i,pos=p)
    g.add_edges_from([(0,1),(1,2),(3,4)],radius=.03)
    h=weld_graph(g,tolerance=tol,remove_self_loops=drop)
    assert nx.has_path(h,0,2) and nx.is_connected(h)
    assert all(d['radius']==.03 for _,_,d in h.edges(data=True))
    assert sum(np.linalg.norm(np.asarray(h.nodes[u]['pos'])-h.nodes[v]['pos']) for u,v in h.edges())==pytest.approx(4.)
    graph,_=sampled(from_networkx(h))
    boundary={i:float(n.position[0]<0) for i,n in graph.nodes.items() if abs(n.position[0])==1}
    pos={i:n.position for i,n in graph.nodes.items()}
    conductance={i:1/np.linalg.norm(pos[e.node_i]-pos[e.node_j]) for i,e in graph.edges.items()}
    return solve_linear_transport(graph,conductance,boundary,length_unit="mm")

@pytest.mark.parametrize("x,tol,drop",[(.005,.01,True),(.005,.01,False),(.02,.01,True)])
def test_short_segment_retains_parent_conduction(x,tol,drop):
    assert conductor(x,tol,drop).dissipated_power_W==pytest.approx(.5)

def test_extreme_short_segment_not_silently_cut():
    with pytest.raises(TransportSolveError,match="current conservation|power balance"):
        conductor(5e-9,1e-8,True)

@pytest.mark.parametrize("scale",[1.,1e-3,1e-6,1e3])
def test_cylinder_features_same_geometry_units(scale):
    fibers=[Fiber(scale*np.array([-a,np.zeros(3),a]),radius=.1*scale) for a in map(np.array,[(1.,2.,2.),(2.,1.,-2.)])]
    net=FiberNetwork(fibers=fibers,dimension=3)
    net.add_crosslink(Crosslink(0,1,.5,.5,np.zeros(3)))
    g,_=sampled(net)
    r=GraphFeatureExtractor3D().extract(g)
    assert r['volume_fraction']==pytest.approx(12*np.pi*.1**2/64,rel=1e-10)
    assert r['specific_surface']*scale==pytest.approx(20.,rel=1e-10)
    assert r['compactness']==pytest.approx((12*np.pi*.1**2)/(24*np.pi*.1)**1.5,rel=1e-10)
