"""Dates and durations are not lattice lengths, image indices or mechanics."""
import numpy as np
import pytest
from fibernet.core.material import Material
from fibernet.sim.homogenization import homogenize_periodic_frame, homogenize_periodic_truss
from fibernet.sim.linear_transport import solve_periodic_linear_transport
from fibernet.sim._ge_periodic_input import prepare, sensitivity_inputs
from test_periodic_frame_homogenization import rings

DTYPES = ('datetime64[ns]', 'timedelta64[ns]', 'datetime64[D]', 'timedelta64[D]')

def _solve(method,g,sh,c,weights=None):
    weights=dict.fromkeys(g.edges,1.) if weights is None else weights
    if method=='transport':
        return solve_periodic_linear_transport(g,c,sh,weights,length_unit='m').conductivity_S_per_m
    if method=='truss':
        return homogenize_periodic_truss(g,c,weights,sh,length_unit='m').stiffness
    return homogenize_periodic_frame(g,c,sh,length_unit='m',material_override=Material(youngs_modulus=1e9)).stiffness

@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('method',['transport','truss','frame'])
def test_periodic_physical_cells_no_temporal_cast(dtype,method):
    g,sh=rings(3)
    v=np.ones(3,dtype=np.int64).astype(dtype)
    c=np.eye(3,dtype=np.int64).astype(dtype)
    invalid=[c,list(c),np.ma.array(c,mask=False)] if method=='transport' else [v,np.ma.array(v,mask=False),np.array([v[0],1,1],dtype=object)]
    if method=='frame':invalid.extend((c,list(c),np.ma.array(c,mask=False)))
    for x in invalid:
        with pytest.raises(ValueError):
            _solve(method,g,sh,x)

@pytest.mark.parametrize('method',['transport','truss','frame'])
@pytest.mark.parametrize('unit',['ns','D'])
def test_periodic_shifts_are_bounded_integers_not_durations(method,unit):
    g,sh=rings(3);k=next(k for k,v in sh.items() if np.any(v))
    c=np.eye(3) if method=='transport' else [1,1,1]
    for v in (np.array(sh[k],dtype='timedelta64['+unit+']'),tuple(np.array(sh[k],dtype='timedelta64['+unit+']')),np.array(sh[k],dtype='datetime64['+unit+']')):
        bad=dict(sh);bad[k]=v
        with pytest.raises((ValueError,TypeError)):
            _solve(method,g,bad,c)

@pytest.mark.parametrize('method',['transport','truss'])
@pytest.mark.parametrize('dtype',DTYPES)
def test_periodic_conductance_and_rigidity_no_temporal_cast(method,dtype):
    g,sh=rings(3);w=dict.fromkeys(g.edges,1.);w[next(iter(w))]=np.array(1,dtype=dtype)[()]
    with pytest.raises(ValueError):
        _solve(method,g,sh,np.eye(3) if method=='transport' else [1,1,1],w)

@pytest.mark.parametrize('method',['truss','frame'])
@pytest.mark.parametrize('dtype',DTYPES)
def test_periodic_live_node_positions_no_temporal_cast(method,dtype):
    g,sh=rings(3);g.nodes[next(iter(g.nodes))].position=np.zeros(3,dtype=np.int64).astype(dtype)
    with pytest.raises(ValueError):
        _solve(method,g,sh,[1,1,1])

@pytest.mark.parametrize('dtype',DTYPES)
def test_ge_input_and_sensitivity_refuse_temporal_cell_or_strain(dtype):
    g,sh=rings(3);v=np.ones(3,dtype=np.int64).astype(dtype);t=np.zeros(6,dtype=np.int64).astype(dtype)
    mat=Material(youngs_modulus=1e9);w=dict.fromkeys(g.edges,1000.)
    for c,s in ((v,np.zeros(6)),([1,1,1],t),([1,1,1],[t[0],0,0,0,0,0])):
        with pytest.raises(ValueError):
            prepare(g,c,sh,length_unit='m',macro_strain=s,material_override=mat,subdivisions=1,load_steps=4)
        with pytest.raises(ValueError):
            sensitivity_inputs(g,c,s,w,'m',4)
    w[next(iter(w))]=np.array(1,dtype=dtype)[()]
    with pytest.raises(ValueError):
        sensitivity_inputs(g,[1,1,1],np.zeros(6),w,'m',4)

@pytest.mark.parametrize('method',['transport','truss','frame'])
def test_numeric_mixed_objects_preserve_exact_valid_response(method):
    g,sh=rings(3);v=np.eye(3) if method=='transport' else np.ones(3)
    ref=_solve(method,g,sh,v)
    q=np.array(v,dtype=np.int64).astype(object)
    q.flat[0]=np.float64(1)
    np.testing.assert_array_equal(_solve(method,g,sh,q),ref)

@pytest.mark.parametrize('dtype',DTYPES)
def test_graph_reject_temporal_geometry_in_constructor_and_mutation(dtype):
    from fibernet.core.structure_graph import StructureGraph
    v=np.array([1,0,0],dtype=dtype)
    g=StructureGraph(3)
    n=g.add_node([0,0,0]);m=g.add_node([1,0,0])
    with pytest.raises(ValueError):
        g.add_node(v)
    with pytest.raises(ValueError):
        StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=5,position=v)],edges=[]))
    with pytest.raises(ValueError):
        StructureGraph(3,box_size=v)
    with pytest.raises(ValueError):
        g.box_size=v
    with pytest.raises(ValueError):
        g.add_edge(n,m,radius=v[0])
    with pytest.raises(ValueError):
        g.add_edge(n,m,internal_points=np.array([v]))
    with pytest.raises(ValueError):
        StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=v[0],position=[0,0,0])],edges=[]))
    assert len(g.nodes)==2 and len(g.edges)==0

@pytest.mark.parametrize('dtype',DTYPES)
def test_finite_transport_quantities_and_live_ids_reject_temporal(dtype):
    from test_linear_transport import network,solve
    g=network([(0,1),(1,2)])
    a=np.array(2,dtype=dtype)[()];b=np.array(0,dtype=dtype)[()]
    with pytest.raises(ValueError):
        solve(g,{0:a,1:6.},[(0,2),(2,0)])
    with pytest.raises(ValueError):
        solve(g,{b:2.,1:6.},[(0,2),(2,0)])
    with pytest.raises(ValueError):
        solve(g,{0:2.,1:6.},[(b,2),(2,0)])
    g.nodes[0].node_id=b
    with pytest.raises(ValueError):
        solve(g,{0:2.,1:6.},[(0,2),(2,0)])

@pytest.mark.parametrize('dtype',DTYPES)
def test_nested_graph_array_temporal_values_rejected_before_promotion(dtype):
    from fibernet.core.structure_graph import StructureGraph
    p=np.array([[0,0,0],[1,0,0]])
    e=np.array([[0,1]])
    with pytest.raises(ValueError):
        StructureGraph.from_numpy(list(p.astype(dtype)),e,dimension=3)
    with pytest.raises(ValueError):
        StructureGraph.from_numpy(p,list(e.astype(dtype)),dimension=3)
    g=StructureGraph.from_numpy(list(p.astype(np.float64)),list(e.astype(np.int64)),dimension=3)
    np.testing.assert_array_equal(g.node_positions(),p)
    assert g.num_edges==1
