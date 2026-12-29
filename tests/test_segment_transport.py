import numpy as np
import pytest
from fibernet.sim.deformed_transport import conductance_from_segment_arclengths
from fibernet.sim.linear_transport import solve_linear_transport
from fibernet.core.structure_graph import StructureGraph

def fixture():
    ids=np.array([2**56+1,2**56+9],np.uint64)
    offsets=np.array([0,2,3],np.int64)
    old=np.array([1.,1.,1.]);new=np.array([2.,3.,2.])
    ref={int(ids[0]):2.,int(ids[1]):3.}
    return ids,offsets,old,new,ref

@pytest.mark.parametrize("policy,expected",[("fixed_area",[.8,1.5]),("volume_preserving",[4/13,.75])])
def test_series_and_reorder(policy,expected):
    ids,off,a,b,ref=fixture()
    old_a=a.copy();old_b=b.copy();old_ref=ref.copy()
    w=conductance_from_segment_arclengths(ids,off,a,b,ref,area_policy=policy)
    assert list(w)==list(map(int,ids))
    np.testing.assert_allclose(list(w.values()),expected,rtol=2e-15,atol=0)
    z=conductance_from_segment_arclengths(ids[::-1],np.array([0,1,3]),a[[2,0,1]],b[[2,0,1]],ref,area_policy=policy)
    assert w==z
    np.testing.assert_array_equal(a,old_a);np.testing.assert_array_equal(b,old_b)
    assert ref==old_ref
    ni=np.array([2**54+1,2**54+7,2**54+9],np.uint64)
    g=StructureGraph.from_numpy(np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]),np.array([[0,1],[1,2]]),np.array([.01,.01]),dimension=3,node_ids=ni,edge_ids=ids)
    ans=solve_linear_transport(g,w,{int(ni[0]):1.,int(ni[2]):0.},length_unit='m')
    assert ans.dissipated_power_W==pytest.approx(1/(1/expected[0]+1/expected[1]),rel=1e-13)
    np.testing.assert_array_equal(ans.edge_ids,ids)

def test_exponent_scaling():
    ids=np.array([2**56+1],np.uint64)
    w=conductance_from_segment_arclengths(ids,[0,1],[1e-250],[1e-100],{int(ids[0]):1e300},area_policy='volume_preserving')
    assert w[int(ids[0])]==pytest.approx(1.,rel=3e-15)
    with pytest.raises(ValueError):
        conductance_from_segment_arclengths(ids,[0,1],[1e-150],[1e150],{int(ids[0]):1e-300},area_policy='volume_preserving')

@pytest.mark.parametrize("field,bad",[
    ("ids",np.array([1.,2.])),("ids",np.array([1,1])),
    ("ids",np.array([2**63,2**63+1],np.uint64)),
    ("ids",np.ma.array([1,2],mask=[True,False])),
    ("off",[0,0,3]),("off",[0,2,4]),("off",[0.,2.,3.]),
    ("off",np.ma.array([0,2,3],mask=[False,True,False])),
    ("a",np.ma.array([1.,1.,1.],mask=[True,False,False])),
    ("a",[0.,1.,1.]),("b",[1.,np.inf,1.]),("b",[1.,np.nan,1.]),
    ("ref",{2**56+1:2.}),("ref",{2**56+1:2.,2**56+9:2**53+1}),
    ("ref",{2**56+1:2.,2**56+8:3.}),("policy",np.array(['fixed_area'])),
])
def test_fail_closed(field,bad):
    ids,off,a,b,ref=fixture()
    k=dict(ids=ids,off=off,a=a,b=b,ref=ref,policy='fixed_area');k[field]=bad
    with pytest.raises(ValueError):
        conductance_from_segment_arclengths(k['ids'],k['off'],k['a'],k['b'],k['ref'],area_policy=k['policy'])
