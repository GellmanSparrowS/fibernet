import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.tiling import tile_periodic_3d
def g():
 return StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=5,position=[0,0,0]),dict(id=7,position=[.4,.2,0])],edges=[dict(id=11,node_i=5,node_j=7)]))
@pytest.mark.parametrize('mut',[
 lambda x:setattr(x.nodes[5],'node_id',9),
 lambda x:setattr(x.edges[11],'edge_id',13),
 lambda x:setattr(x.edges[11],'node_i',5.0),
 lambda x:setattr(x.nodes[5],'position',np.array(['0','0','0'])),
 lambda x:setattr(x.nodes[5],'position',np.array([True,False,False])),
 lambda x:setattr(x.nodes[5],'position',np.array([2**53+1,0,0],dtype=np.int64)),
 lambda x:setattr(x.nodes[5],'position',np.ma.array([1.,0.,0.],mask=[1,0,0])),
])
def test_live_source_corruption_rejected(mut):
 x=g();mut(x)
 with pytest.raises(ValueError):tile_periodic_3d(x,[1,1,1],{},1)
def test_exact_integer_source_allowed():
 x=g();x.nodes[5].position=np.array([1,0,0],dtype=np.int64)
 y=tile_periodic_3d(x,[1,1,1],{},1)
 np.testing.assert_array_equal(y.graph.nodes[5].position,[1.,0,0])

@pytest.mark.parametrize('attr,value',[
 ('_next_node_id',True),('_next_edge_id',np.bool_(True)),
 ('_next_node_id',np.int64(2**63-1)),('_next_edge_id',np.int64(2**63-1)),
 ('_next_node_id',7),('_next_edge_id',11),
])
def test_live_source_allocator_rejected_before_arithmetic(attr,value):
 import warnings
 x=g();setattr(x,attr,value)
 with warnings.catch_warnings():
  warnings.simplefilter('error',RuntimeWarning)
  with pytest.raises(ValueError,match='allocator'):tile_periodic_3d(x,[1,1,1],{},(2,1,1))

def test_source_lift_cancellation_is_not_silently_repaired():
 from fractions import Fraction
 sh=2**31-1; x=float(.1*sh)
 exact=Fraction(float(.1))*sh-Fraction(x);assert exact!=0
 g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=5,position=[0.,0.,0.]),dict(id=7,position=[-x,0.,0.])],edges=[dict(id=11,node_i=5,node_j=7)]))
 with pytest.raises(ValueError,match="source lifted edge geometry"):
  tile_periodic_3d(g,[.1,.1,.1],{11:(sh,0,0)},(2,1,1))

def test_numpy_int64_edge_key_counter_check_does_not_overflow():
 import warnings
 x=g();old=x._edges.pop(11);new=np.int64(2**63-1)
 old.edge_id=new;x._edges[new]=old;x._next_edge_id=0
 with warnings.catch_warnings():
  warnings.simplefilter('error',RuntimeWarning)
  with pytest.raises(ValueError,match='allocator'):tile_periodic_3d(x,[1,1,1],{},(2,1,1))

@pytest.mark.parametrize('dtype',['datetime64[ns]','timedelta64[ns]','datetime64[D]','timedelta64[D]'])
@pytest.mark.parametrize('container',['vector','matrix','row_array','object_scalar','source_position'])
def test_temporal_geometry_not_coerced(dtype,container):
    x=g()
    vals=np.array([1,1,1],dtype=dtype)
    if container=='vector':
        cell=vals
    elif container=='matrix':
        cell=np.eye(3,dtype=np.int64).astype(dtype)
    elif container=='row_array':
        cell=[r for r in np.eye(3,dtype=np.int64).astype(dtype)]
    elif container=='object_scalar':
        cell=np.array([vals[0],1,1],dtype=object)
    else:
        x.nodes[5].position=vals
        cell=[1,1,1]
    with pytest.raises(ValueError):
        tile_periodic_3d(x,cell,{},1)

@pytest.mark.parametrize('repeats',[
    np.timedelta64(1,'ns'),np.datetime64(1,'ns'),
    np.array([1,1,1],dtype='timedelta64[ns]'),np.array([1,1,1],dtype='datetime64[ns]'),
    [np.timedelta64(1,'ns'),1,1], np.array([np.timedelta64(1,'ns'),1,1],dtype=object),
    iter([np.timedelta64(1,'ns'),1,1]),
])
def test_temporal_repeats_not_integer_counts(repeats):
    with pytest.raises(ValueError):
        tile_periodic_3d(g(),[1,1,1],{},repeats)

def test_temporal_grid_contract_shared():
    from fibernet.core._grid_contract import normalize_grid
    for v in (np.timedelta64(1,'ns'), [np.timedelta64(1,'ns'),1,1],
              np.array([1,1,1],dtype='timedelta64[ns]')):
        with pytest.raises(ValueError):
            normalize_grid(v,3)
    assert normalize_grid(np.array([1,2,3],dtype=np.int64),3)==(1,2,3)

def test_preserve_mixed_exact_numeric_inputs():
    x=g()
    x.nodes[5].position=np.array([np.int64(1), np.float64(.25), 0],dtype=object)
    y=tile_periodic_3d(x,np.array([np.int64(2),np.float64(1.),np.int64(1)],dtype=object),{},np.array([np.int64(1),1,1],dtype=object))
    np.testing.assert_array_equal(y.graph.nodes[5].position,[1.,.25,0.])
    np.testing.assert_array_equal(y.cell,np.diag([2.,1.,1.]))

@pytest.mark.parametrize('dtype',['datetime64[ns]','timedelta64[ns]'])
def test_temporal_false_mask_positions(dtype):
    x=g()
    x.nodes[5].position=np.ma.array(np.array([1,1,1],dtype=dtype),mask=False)
    with pytest.raises(ValueError):
        tile_periodic_3d(x,[1,1,1],{},1)

def test_exact_longdouble_cell_remains_supported():
    x=g()
    y=tile_periodic_3d(x,np.array([.5,2.,1.],dtype=np.longdouble),{},1)
    np.testing.assert_array_equal(y.cell,np.diag([.5,2.,1.]))
