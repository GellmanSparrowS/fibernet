"""Synthetic regressions for stable graph mutation, physical units and specimen identity."""
import copy
import numpy as np
import pytest
import fibernet as fn
from fibernet.core.transforms import make_translate, make_rotate
from fibernet.core.transform import create_pattern
from fibernet.utils.geometry import point_to_segment_distance

def test_parallel_edge_representatives_and_sparse_ids_survive_copy_and_roundtrip():
    ids=[2**54+9,2**54+1,2**54+4,2**54+3]
    g=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.],[2.,0.]],[[0,1],[1,0],[0,1],[1,2]],edge_ids=ids)
    g.edges[ids[1]].metadata['tag']='survivor'
    for h in (g,g.copy()):
        assert h.add_edge(0,1)==ids[0]
        h.remove_edge(ids[2])
        h.remove_edge(ids[0])
        assert h.add_edge(1,0)==ids[1]
        assert h.edges[ids[1]].metadata['tag']=='survivor'
        assert not h._parallel_edges
        h.remove_edge(ids[1])
        new=h.add_edge(0,1)
        assert new>max(ids) and h.add_edge(1,0)==new
        h.remove_node(1)
        assert h.num_edges==0 and not h._edge_set and not h._parallel_edges
    record=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.]],[[0,1],[0,1]],edge_ids=ids[:2]).to_dict()
    h=fn.StructureGraph.from_dict(record)
    first=min(ids[:2]);last=max(ids[:2])
    assert h.add_edge(0,1)==first
    h.remove_edge(first)
    assert h.add_edge(0,1)==last

def test_simple_graph_remove_does_not_iterate_remaining_edges():
    class NoScan(dict):
        def items(self):
            raise AssertionError('remove_edge must not scan remaining edges')
    g=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.],[2.,0.]],[[0,1],[1,2],[0,1]])
    g._edges=NoScan(g._edges)
    g.remove_edge(1)
    g.remove_edge(0)
    assert g.add_edge(0,1)==2

@pytest.mark.parametrize('dim',[2,3])
def test_reflect_box_boundary_tile_and_latest_metadata(dim,tmp_path):
    p=np.array(list(__import__('itertools').product((0.,1.),repeat=dim)))
    edges=[(i,j) for i in range(len(p)) for j in range(i+1,len(p)) if np.count_nonzero(p[i]-p[j])==1]
    g=fn.StructureGraph.from_numpy(p,edges,dimension=dim,box_size=np.ones(dim))
    for node in g.nodes.values():
        flags=[]
        for v in node.position[:dim]:flags.extend((v==0.,v==1.))
        node.boundary=tuple(flags+[False]*(6-2*dim))
    g.metadata['label']='original'
    r=fn.scale(g,-1)
    np.testing.assert_array_equal(r.box_size,g.box_size)
    assert r.nodes[0].boundary == tuple(v for i in range(0,6,2) for v in g.nodes[0].boundary[i:i+2][::-1])
    np.testing.assert_array_equal(fn.scale(r,-1).node_positions(),g.node_positions())
    tile=fn.tile_2d if dim==2 else fn.tile_3d
    a=tile(r,(1,)*dim)
    t=tile(a,(2,)+(1,)*(dim-1))
    assert t.metadata['tiling']['grid']==[2]+[1]*(dim-1)
    assert t.metadata['label']=='original'
    assert a.metadata['tiling']['grid']==[1]*dim
    assert t.num_nodes==3*2**(dim-1)
    for node in t.nodes.values():
        assert node.boundary[0]==(node.position[0]==-1)
        assert node.boundary[1]==(node.position[0]==1)
    path=tmp_path/'t.json';t.save_json(path)
    assert fn.StructureGraph.load_json(path).metadata==t.metadata

def test_compose_doc_and_empty_chain_detach():
    g=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.]],[[0,1]])
    h=fn.compose(g,make_translate([5,0]),make_rotate(90),fn.mirror_x)
    np.testing.assert_allclose(h.node_positions(),[[0,5,0],[0,6,0]],atol=1e-14)
    trial=fn.compose(g,*[])
    trial.displace_node(0,[1,2])
    trial.edges[0].material.extra['x']=[1]
    np.testing.assert_array_equal(g.nodes[0].position,[0,0,0])
    assert not g.edges[0].material.extra

@pytest.mark.parametrize('s',[1,1e-6,1e-100,1e100])
def test_point_segment_distance_units_endpoints_and_zero(s):
    a=np.zeros(2); b=np.array([.8,0])*s
    assert point_to_segment_distance(np.array([.4,.1])*s,a,b)/s==pytest.approx(.1)
    assert point_to_segment_distance(np.array([-1.,0])*s,a,b)/s==pytest.approx(1)
    assert point_to_segment_distance(np.array([2.,0])*s,a,b)/s==pytest.approx(1.2)
    assert point_to_segment_distance(np.array([.4,.1])*s,a,a)/s==pytest.approx(np.hypot(.4,.1))

def test_grid_patterns_exact_num_units_and_bad_name():
    base=fn.FiberNetwork(fibers=[fn.Fiber.straight([0,0,0],[1,0,0],radius=.1)])
    for n in (5,7,11):
        g=create_pattern(base,'grid',n)
        assert g.num_fibers==n
        assert sum(f.length for f in g.fibers)==pytest.approx(n)
    with pytest.raises(ValueError):create_pattern(base,'misnamed')
    with pytest.raises(ValueError):create_pattern(base,'grid',5,nx=1,ny=2)
    assert base.num_fibers==1

def test_fem_specimen_reference_geometry_material_ids_and_save(tmp_path):
    pytest.importorskip('torch')
    from fibernet.ml.beam_frame_fem import BeamFrameFEM
    from fibernet.sim.accelerated import SimResult
    ids=[2**54+7,2**54+1]
    g=fn.StructureGraph.from_numpy([[0.,0.],[10.,0.]],[[0,1]],radii=.1,node_ids=ids,edge_ids=[2**54+11])
    fem=BeamFrameFEM(E=1000.,nu=.25)
    raw=fem.stretch_test(g,target_stretch=1.01,dim=2,pct=.5)
    result=fem.to_sim_result(raw,g)
    path=tmp_path/'result.json';result.save(path,detailed=True)
    reordered=fn.StructureGraph.from_dict(g.to_dict())
    restored=SimResult.load(path);restored.compute_detailed(reordered)
    np.testing.assert_allclose(restored.edge_stretches,[1.01])
    np.testing.assert_allclose(restored.edge_forces,result.edge_forces)
    for changed in ('geometry','material','radius','unit'):
        wrong=g.copy()
        if changed=='geometry':wrong.set_node_position(ids[1],[20.,0.])
        if changed=='material':wrong.edges[2**54+11].material.youngs_modulus *= 2
        if changed=='radius':wrong.edges[2**54+11].radius *= 2
        if changed=='unit':wrong.metadata['units']={'length':'mm'}
        before=restored.to_dict(detailed=True)
        with pytest.raises(ValueError,match='reference specimen'):
            restored.compute_detailed(wrong)
        assert restored.to_dict(detailed=True)==before
