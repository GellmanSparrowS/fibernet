"""Direct numerical graph construction preserves stable IDs and graph caches."""
import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph


def test_numpy_input_preserves_rows_stable_ids_and_detaches():
    p=np.array([[0.,0.],[1.,0.],[0.,1.],[0.,0.]])
    ij=np.array([[0,1],[1,0],[1,2],[2,3]])
    radii=np.array([.1,.2,.3,.4])
    ids=np.array([2**54+5,2**54+1,2**64-2,2**54],dtype=np.uint64)
    eids=np.array([2**55+7,2**55+1,2**55,2**55+9],dtype=np.uint64)
    g=StructureGraph.from_numpy(p,ij,radii,node_ids=ids,edge_ids=eids,box_size=[1,1])
    assert tuple(g.nodes)==tuple(map(int,ids))
    assert tuple(g.edges)==tuple(map(int,eids))
    assert g.dimension==2 and g.num_nodes==4 and g.num_edges==4
    for index,k in enumerate(ids):
        np.testing.assert_array_equal(g.nodes[int(k)].position,[*p[index],0.])
    for k,(a,b),r in zip(eids,ij,radii):
        e=g.edges[int(k)]
        assert (e.node_i,e.node_j,e.radius)==(int(ids[a]),int(ids[b]),r)
        assert e.internal_points is None
    first,other=int(eids[0]),int(eids[1])
    assert g.edges[first].material is not g.edges[other].material
    p[:]=100.;ij[:]=0;radii[:]=99.
    ids[:]=0;eids[:]=0
    np.testing.assert_array_equal(g.nodes[2**54+5].position,[0.,0.,0.])
    assert g.edges[first].radius==.1
    assert g.add_node([0.,0.])==2**54+5
    assert g.add_edge(2**54+5,2**54+1)==first
    g.remove_edge(first)
    assert g.add_edge(2**54+5,2**54+1)==other
    assert g.add_node([2.,2.],merge=False)==2**64-1
    assert g.add_edge(2**54+5,2**64-1)==2**55+10
    g.edges[other].material.youngs_modulus=123.
    assert g.edges[2**55].material.youngs_modulus!=123.
    assert StructureGraph.from_dict(g.to_dict()).to_dict()==g.to_dict()


@pytest.mark.parametrize("positions",[
    [0,1],[[1,2,3,4]],[[0,float("nan")]],[[True,0]],[[0,"1"]],
    [[np.timedelta64(0),0]],[[np.timedelta64(1,"s"),0]],
    np.array([[1j,0]]),np.ma.array([[1.,2.]],mask=[[False,True]])
])
def test_numpy_input_rejects_invalid_coordinates(positions):
    with pytest.raises(ValueError):StructureGraph.from_numpy(positions,[])


@pytest.mark.parametrize("edges",[
    [[0,0]],[[0,-1]],[[0,2]],[[0,1.]],[[False,1]],
    [[np.timedelta64(0),1]],[[np.timedelta64(0,"s"),1]],
    [[0,1,2]],np.array([[0,2**64-1]],dtype=np.uint64),
    np.ma.array([[0,1]],mask=[[False,True]])
])
def test_numpy_input_rejects_invalid_edge_rows(edges):
    with pytest.raises(ValueError):StructureGraph.from_numpy([[0,0],[1,0]],edges)


@pytest.mark.parametrize("kwargs",[
    dict(radii=0),dict(radii=-1),dict(radii=np.nan),dict(radii=True),
    dict(radii=[.1,.2]),dict(radii="0.1"),dict(radii=np.ma.array([.1],mask=True)),
    dict(node_ids=[1,1]),dict(node_ids=[1,2.0]),dict(node_ids=[1,True]),
    dict(node_ids=[1,-2]),dict(node_ids=[1]),dict(edge_ids=[False]),
    dict(edge_ids=[-1]),dict(edge_ids=[1,2]),dict(tolerance=-1),
    dict(tolerance=True),dict(tolerance=float("inf")),dict(tolerance=10**400),
    dict(box_size=[1]),dict(box_size=[1,float("nan")]),
    dict(node_ids=[np.timedelta64(0),1]),dict(edge_ids=[np.timedelta64(0,"s")]),
    dict(radii=np.timedelta64(1)),dict(tolerance=np.timedelta64(1,"s")),
    dict(dimension=np.array([2])),dict(dimension=np.array(2)),dict(dimension=2.),dict(dimension=True),
])
def test_numpy_input_rejects_invalid_attributes(kwargs):
    with pytest.raises(ValueError):StructureGraph.from_numpy([[0,0],[1,0]],[[0,1]],**kwargs)


def test_spatial_hash_ties_and_unbounded_keys_match_scalar_ingestion():
    p=np.array([[.5,0.,0.],[1.5,-.5,0.],[-1.5,.5,0.],
        [np.nextafter(.5,1.),0.,0.],[1e20,-1e20,0.],
        [float(-(2**63)),0.,0.]])
    ids=[7,3,9,11,17,19]
    expected=StructureGraph.from_dict(dict(tolerance=1.,dimension=3,
        nodes=[dict(id=k,position=x.tolist()) for k,x in zip(ids,p)]))
    actual=StructureGraph.from_numpy(p,[],dimension=3,tolerance=1.,node_ids=ids)
    assert actual._spatial_hash==expected._spatial_hash
    assert actual.to_dict()==expected.to_dict()
    for pt in p:assert actual.add_node(pt)==expected.add_node(pt)
    actual.remove_node(17);expected.remove_node(17)
    assert actual._spatial_hash==expected._spatial_hash
    # Also exercise vector range without the arbitrary-int fallback.
    q=p[:4]
    a=StructureGraph.from_numpy(q,[],dimension=3,tolerance=1.)
    b=StructureGraph.from_dict(dict(tolerance=1.,dimension=3,
                  nodes=[dict(position=x.tolist()) for x in q]))
    assert a._spatial_hash==b._spatial_hash


def test_empty_graph_and_defaults():
    g=StructureGraph.from_numpy(np.empty((0,3)),np.empty((0,2),dtype=int),dimension=3)
    assert g.num_nodes==g.num_edges==0
    assert g.add_node([0,0,0],merge=False)==0
    p=np.array([[0.,0.,0.],[1.,2.,3.]])
    h=StructureGraph.from_numpy(p,[[0,1]],dimension=np.int64(3))
    assert h.num_edges==1 and h.edges[0].radius==.1
    assert h.to_numpy()[1].tolist()==[[0,1]]


def test_exact_array_and_dict_identity_with_huge_python_ids():
    p=np.array([[0.,0.,0.],[.3,.4,.5],[.5,.1,.3]])
    ij=np.array([[0,1],[2,1],[1,0]],dtype=np.int16)
    ids=[2**130+3,2**130+1,2**130]
    eids=[2**140+7,2**140,2**140+1]
    radii=np.array([.02,.03,.04])
    a=StructureGraph.from_numpy(p,ij,radii,dimension=3,node_ids=ids,edge_ids=eids)
    b=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=k,position=x.tolist()) for k,x in zip(ids,p)],
                            edges=[dict(id=k,node_i=ids[i],node_j=ids[j],radius=r)
                                   for k,(i,j),r in zip(eids,ij,radii)]))
    assert a.to_dict()==b.to_dict()
    assert a._edge_set==b._edge_set and a._spatial_hash==b._spatial_hash
    assert a.add_node([3.,3.,3.],merge=False)==max(ids)+1
    assert a.add_edge(ids[0],max(ids)+1)==max(eids)+1


def test_vector_hash_int64_limit_and_scaled_overflow():
    p=np.array([[np.nextafter(float(2**63),0),0.,0.],
                [float(-(2**63)),0.,0.]])
    a=StructureGraph.from_numpy(p,[],dimension=3,tolerance=1.)
    b=StructureGraph.from_dict(dict(dimension=3,tolerance=1.,
                    nodes=[dict(position=x.tolist()) for x in p]))
    assert a._spatial_hash==b._spatial_hash
    with pytest.raises(ValueError,match="spatial hash"):
        StructureGraph.from_numpy([[1e308,0]],[],tolerance=1e-12)


def test_numpy_input_periodic_transport_matches_serialized_graph():
    from fibernet.sim.linear_transport import solve_periodic_linear_transport
    n=3
    grid=np.indices((n,)*3).reshape(3,-1).T
    p=(grid+np.random.default_rng(27).uniform(-.05,.05,grid.shape))*1e-3
    rows=np.arange(len(p)).reshape((n,)*3)
    ends=[];shifts={};conduct={}
    node_ids=np.arange(len(p),dtype=np.int64)+2**54
    edge0=2**55
    for d in np.eye(3,dtype=int):
        q=grid+d
        for i,j in enumerate(rows[tuple((q%n).T)]):
            k=edge0+len(ends);ends.append((i,int(j)));shifts[k]=tuple(map(int,q[i]//n))
            conduct[k]=1e-5*(1+i%3)
    edge_ids=np.arange(len(ends),dtype=np.int64)+edge0
    ends=np.asarray(ends)
    a=StructureGraph.from_numpy(p,ends,.00004,dimension=3,node_ids=node_ids,edge_ids=edge_ids)
    b=StructureGraph.from_dict(a.to_dict())
    C=np.eye(3)*n*1e-3
    x=solve_periodic_linear_transport(a,C,shifts,conduct,length_unit="m")
    y=solve_periodic_linear_transport(b,C,shifts,conduct,length_unit="m")
    assert x.edge_ids==y.edge_ids==tuple(edge_ids) and x.winding_rank==y.winding_rank==3
    np.testing.assert_array_equal(x.conductivity_S_per_m,y.conductivity_S_per_m)
    np.testing.assert_array_equal(x.edge_current_A_per_lattice_V,y.edge_current_A_per_lattice_V)


def test_numpy_export_preserves_dense_row_order_parallel_and_empty():
    p=np.array([[0.,0.],[1.,0.],[0.,1.]])
    nodes=[2**66+5,2**66,2**66+3];edges=[2**67+8,2**67+1,2**67]
    g=StructureGraph.from_numpy(p,[[0,1],[1,0],[2,1]],[.1,.2,.3],
                               node_ids=nodes,edge_ids=edges)
    pos,ij,r=g.to_numpy()
    np.testing.assert_array_equal(pos,[[1.,0.,0.],[0.,1.,0.],[0.,0.,0.]])
    np.testing.assert_array_equal(ij,np.array([[2,0],[0,2],[1,0]],dtype=np.int32))
    np.testing.assert_array_equal(r,[.1,.2,.3])
    assert ij.dtype==np.int32 and tuple(g.edges)==tuple(edges)
    for k in edges:g.remove_edge(k)
    assert g.to_numpy()[1].shape==(0,2) and g.to_numpy()[1].dtype==np.int32

def test_bulk_exact_float64_coordinates_and_clear_masks():
    from fibernet import StructureGraph
    e=np.array([[0,1]],np.int64)
    for p in (
        np.array([[2**53+1,0,0],[2**53+2,0,0]],dtype=np.int64),
        [[2**53+1,0.,0.],[2**53+2,0.,0.]],
        np.ma.array([[0.,0.,0.],[1.,0.,0.]],mask=False),
    ):
        with pytest.raises(ValueError):StructureGraph.from_numpy(p,e,.1,dimension=3)
    p=np.array([[0.,0.,0.],[1.,0.,0.]])
    for kwargs in (dict(node_ids=np.ma.array([0,1],mask=False)),dict(edge_ids=np.ma.array([0],mask=False))):
        with pytest.raises(ValueError):StructureGraph.from_numpy(p,e,.1,dimension=3,**kwargs)
    with pytest.raises(ValueError):StructureGraph.from_numpy(p,np.ma.array(e,mask=False),.1,dimension=3)
    with pytest.raises(ValueError):StructureGraph.from_numpy(p,e,np.ma.array(.1,mask=False),dimension=3)
    g=StructureGraph.from_numpy(np.array([[2**53,0,0],[2**53+2,0,0]],dtype=np.int64),e,.1,dimension=3,tolerance=1.)
    assert g.num_edges==1
    assert np.ptp(g.node_positions()[:,0])==2
    if np.finfo(np.longdouble).eps<np.finfo(float).eps:
        p=np.array([[0.,0.,0.],[1.,0.,0.]],dtype=np.longdouble);p[1,0]=np.nextafter(np.longdouble(1),np.longdouble(2))
        with pytest.raises(ValueError):StructureGraph.from_numpy(p,e,.1,dimension=3)

def test_bulk_stable_id_handoff_to_sparse_beam_fem():
    from fibernet import StructureGraph
    from fibernet.ml.beam_frame_fem import BeamFrameFEM
    p=np.array([[0.,0.,0.],[1e-5,0.,0.]])
    ids=np.array([2**54+3,2**54+1],np.int64)
    g=StructureGraph.from_numpy(p,np.array([[0,1]]),.5e-6,dimension=3,node_ids=ids,edge_ids=[2**55+1],tolerance=1e-13)
    P,E,R=g.to_numpy();order=sorted(g.nodes);fixed=order.index(int(ids[0]));loaded=order.index(int(ids[1]));f=np.zeros_like(P);f[loaded,0]=1e-10
    result=BeamFrameFEM(1e9,.33).solve_3d(E.T,P,R,fixed_nodes=[fixed],forces=f,damping=0.)
    expect=1e-10*1e-5/(1e9*np.pi*(.5e-6)**2)
    np.testing.assert_allclose(result['u'][loaded,0],expect,rtol=1e-10,atol=1e-24)


def test_bulk_rejects_exact_rational_values_that_would_collapse_geometry():
    from fractions import Fraction
    points=[[Fraction(2**53),0],[Fraction(2**53+1),0]]
    for p in (points,np.asarray(points,dtype=object)):
        with pytest.raises(ValueError):
            StructureGraph.from_numpy(p,[[0,1]],dimension=3,tolerance=1.)


def test_bulk_rejects_unrepresentable_tolerance_before_spatial_cache():
    tiny=np.longdouble('1e-400')
    if tiny!=0:
        with pytest.raises(ValueError,match='tolerance'):
            StructureGraph.from_numpy([[0.,0.]],[],tolerance=tiny)
    with pytest.raises(ValueError,match='tolerance'):
        StructureGraph.from_numpy([[0.,0.]],[],tolerance=2**53+1)
