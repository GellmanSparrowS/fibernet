"""Public electrostatic interval surface: exact existing owner, truthful row order."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from fibernet.sim import electrostatics
from fibernet.sim.electrostatics import advance_passive_charge
from fibernet.sim._charge_relaxation import advance_passive_charge as private_advance

def test_public_function_retains_existing_owner_and_stable_row_order():
    assert "advance_passive_charge" in electrostatics.__all__
    ids = (2**55+5, 2**55+1)
    q = np.array([2e-15, -2e-15]);a=np.ones(2)*1e15
    B=csr_matrix([[0.,1e-9],[1e-9,0.]])
    x,h=advance_passive_charge(q,a,B,[0.,0.],1e-6)
    y,k=private_advance(q,a,B,[0.,0.],1e-6)
    np.testing.assert_array_equal(x,y);assert h==k
    exact=q*np.exp(-2)
    np.testing.assert_allclose(x,exact,rtol=1e-13,atol=0)
    assert h==pytest.approx(.5*float(np.dot(a*q,q)-np.dot(a*x,x)),rel=1e-13)
    assert dict(zip(ids,x))[ids[0]]>0 and dict(zip(ids,x))[ids[1]]<0
    assert np.array_equal(q,[2e-15,-2e-15])
    assert not np.shares_memory(q,x)

def test_public_dense_coupled_route():
    q=np.array([1.,-2.]);A=np.array([[2.,.5],[.5,3.]])
    B=np.array([[0.,.3],[.3,0.]])
    x,h=advance_passive_charge(q,A,B,[.2,.1],.4)
    y,k=private_advance(q,A,B,[.2,.1],.4)
    np.testing.assert_array_equal(x,y);assert h==k

@pytest.mark.parametrize("pos,value",[
    (0,np.ma.array([1.,-1.],mask=[True,False])),
    (0,[np.timedelta64(1,'s'),1.]),
    (1,np.ma.array(np.eye(2),mask=[[True,False],[False,False]])),
    (2,[[0.,np.timedelta64(1,'s')],[1.,0.]]),
    (3,[np.ma.masked,0.]),
    (4,np.timedelta64(1,'s')),
])
def test_public_rejects_invisible_masks_and_temporal_values(pos,value):
    args=[[1.,-1.],np.eye(2),[[0.,1.],[1.,0.]],[0.,0.],.1]
    args[pos]=value
    with pytest.raises(ValueError,match="masked|date|duration"):
        advance_passive_charge(*args)

@pytest.mark.parametrize("sparse",[False,True])
@pytest.mark.parametrize("pos,value",[
    (0,[True,-1.]),
    (0,[2**53+1,2**53]),
    (0,[2**53+1,float(2**53)]),
    (0,np.array([2**53+1,2**53],dtype=np.int64)),
    (0,np.array([2**64-1,2**64-2],dtype=np.uint64)),
    (3,[True,0.]),
    (4,True),
])
def test_nonphysical_mixed_inputs_and_precision_loss(sparse,pos,value):
    B=csr_matrix([[0.,1.],[1.,0.]]) if sparse else [[0.,1.],[1.,0.]]
    A=np.ones(2) if sparse else np.eye(2)
    args=[[1.,-1.],A,B,[0.,0.],.1];args[pos]=value
    with pytest.raises(ValueError,match="non-boolean|exactly"):
        advance_passive_charge(*args)

@pytest.mark.parametrize("mode",["dense","sparse"])
def test_wide_floating_values_checked_before_promotion(mode):
    if np.finfo(np.longdouble).eps>=np.finfo(float).eps:
        pytest.skip("longdouble adds no precision on this platform")
    q=np.array([np.longdouble(1)+np.longdouble(2)**-60,1],dtype=np.longdouble)
    B=csr_matrix([[0.,1.],[1.,0.]]) if mode=="sparse" else [[0.,1.],[1.,0.]]
    A=np.ones(2) if mode=="sparse" else np.eye(2)
    with pytest.raises(ValueError,match="exactly"):
        advance_passive_charge(q,A,B,[0.,0.],.1)

def test_mixed_booleans_in_capacitance_and_branches():
    for a,b in (([[True,0.],[0.,1.]],[[0.,1.],[1.,0.]]),
                (np.eye(2),[[0.,True],[1.,0.]])):
        with pytest.raises(ValueError,match="non-boolean"):
            advance_passive_charge([1.,-1.],a,b,[0.,0.],.1)
    with pytest.raises(ValueError,match="non-boolean"):
        advance_passive_charge([1.,-1.],np.ones(2),csr_matrix([[False,True],[True,False]]),[0.,0.],.1)

def test_exact_large_integers_remain_admitted():
    q=np.array([2**53,2**53+2],dtype=np.int64)
    x,h=advance_passive_charge(q,[1.,1.],csr_matrix([[0.,1.],[1.,0.]]),[0.,0.],.1)
    assert h==pytest.approx(4*(-np.expm1(-.4))/4,rel=1e-12)

def test_nonstandard_array_providers_fail_before_promotion():
    import array
    class Provider:
        def __init__(self,v):self.v=v
        def __array__(self,dtype=None,copy=None):return self.v
    for row in (array.array('q',[0,2**53+1]),
                memoryview(array.array('q',[0,2**53+1])),
                Provider(np.array([0,2**53+1],dtype=np.int64)),
                Provider(np.array([False,True]))):
        with pytest.raises(ValueError,match="plain NumPy"):
            advance_passive_charge([1.,-1.],np.eye(2),[row,[float(2**53),0.]],np.zeros(2),1e-16)
    with pytest.raises(ValueError,match="plain NumPy"):
        advance_passive_charge(Provider(np.ma.array([1.,-1.],mask=[True,False])),
                               np.eye(2),[[0.,1.],[1.,0.]],np.zeros(2),.1)

def test_real_float64_memmap_remains_supported(tmp_path):
    q=np.memmap(tmp_path/'charge.bin',dtype=np.float64,mode='w+',shape=(2,))
    q[:]=[1.,-1.]
    end,heat=advance_passive_charge(q,[1.,1.],csr_matrix([[0.,1.],[1.,0.]]),[0.,0.],.1)
    np.testing.assert_allclose(end,np.array([1.,-1.])*np.exp(-.2))
    assert heat>0 and np.array_equal(q,[1.,-1.])
