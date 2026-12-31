"""Desktop welding preserves physical parallel edges and cache identity."""
import numpy as np
import pytest
from fibernet import StructureGraph
from FiberScope.fslab.simcache import run_stretch, RunConfig, ENGINE_VERSION, ENGINE_SRC_HASH, engine_src_hash
from FiberScope.fslab.structure import StructureFactory
from FiberScope.fslab.welding import IntersectionWelder

@pytest.mark.parametrize("grid_y,count,force",[(1,8,40.),(2,14,60.)])
def test_weld_preserves_coincident_parallel_physical_rods(grid_y,count,force):
    factory=StructureFactory(grid_x=1,grid_y=grid_y,n_pts_per_side=0)
    results=[]
    for weld in (False,True):
        cfg=RunConfig(target_stretch=1.1,stiffness=100.,use_bending=False,use_contact=False,
                      n_increments=1,num_steps=1,save_interval=1,weld_intersections=weld)
        y=run_stretch(factory,cfg,use_cache=False)
        assert y.n_edges==count
        assert y.force_curve[-1]==pytest.approx(force)
        results.append(y)
    assert results[1].edge_rest.sum()==pytest.approx(results[0].edge_rest.sum())

@pytest.mark.parametrize("scale",[1.,.1,.01,.001,.0001,.00001])
def test_crossing_scale_invariant(scale):
    p=scale*np.array([[-.5,0.],[.5,0.],[0.,-.5],[0.,.5]])
    g=StructureGraph.from_numpy(p,[[0,1],[2,3]],[.01*scale,.02*scale],dimension=2)
    h=IntersectionWelder(tolerance=.001*scale).apply(g)
    assert h.num_nodes==5 and h.num_edges==4
    assert sum(np.linalg.norm(h.nodes[e.node_i].position-h.nodes[e.node_j].position) for e in h.edges.values())==pytest.approx(2*scale)
    assert sorted(e.metadata['weld_parent_edge_id'] for e in h.edges.values())==[0,0,1,1]

@pytest.mark.parametrize('ids',[[1,0],[9,23]])
def test_sparse_or_reversed_edge_ids_preserve_radii(ids):
    g=StructureGraph.from_numpy([[0,0],[2,0],[0,2],[2,2]],[[0,1],[2,3]],[.01,.03],edge_ids=ids)
    h=IntersectionWelder().apply(g)
    assert [(h.nodes[e.node_i].position[1],e.radius) for e in h.edges.values()]==[(0.,.01),(2.,.03)]
    assert [e.metadata['weld_parent_edge_id'] for e in h.edges.values()]==ids

def test_weld_cache_identity_updated():
    assert ENGINE_VERSION!='e2v16'
    assert engine_src_hash()==ENGINE_SRC_HASH
