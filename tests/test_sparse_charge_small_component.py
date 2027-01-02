"""Bounded high-precision fallback for physically valid small RC components."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import csr_matrix, block_diag
from fibernet.sim.electrostatics import advance_passive_charge
from fibernet.sim._sparse_charge_relaxation import advance, advance_with_small_component_fallback

def chain(n):
    a=np.diag(np.full(n-1,.2),1)
    return a+a.T

def exact(q,a,B,g,dt):
    L=np.diag(B.sum(1)+g)-B
    y=expm(-dt*L*a[None,:])@q
    heat=.5*float(np.dot(a*q,q)-np.dot(a*y,y))
    return y,heat

def test_small_high_dynamic_range_component_uses_certified_fallback():
    B=chain(4);q=np.array([1.,1.+1e-10,1.2,1.3]);a=np.ones(4);g=np.array([.2,0.,0.,0.])
    i,j=np.nonzero(np.triu(B,1));edge=np.c_[i,j];conductance=B[i,j]
    with pytest.raises(ValueError,match="component dynamic range"):
        advance(q,a,edge,conductance,g,.1)
    y,h,d=advance_with_small_component_fallback(q,a,edge,conductance,g,.1)
    x,k=exact(q,a,B,g,.1)
    np.testing.assert_allclose(y,x,rtol=1e-13,atol=1e-14)
    assert h==pytest.approx(k,rel=1e-12)
    assert d["small_component_count"]==1 and d["energy_rel"]<1e-10

def test_mixed_components_and_order_are_preserved():
    B=block_diag((chain(4),chain(3)),format='csr')
    q=np.array([1.,1.+1e-10,1.2,1.3,-.4,.6,-1.]);a=np.array([1.,1.,1.,1.,.7,.8,1.1]);g=np.array([.2,0.,0.,0.,0.,.1,0.])
    expected,heat=exact(q,a,B.toarray(),g,.1)
    perm=np.array([6,1,4,0,2,5,3]);Bp=B[perm,:][:,perm].tocsr();Bp.sort_indices()
    x,h=advance_passive_charge(q[perm],a[perm],Bp,g[perm],.1)
    np.testing.assert_allclose(x[np.argsort(perm)],expected,rtol=1e-13,atol=1e-14)
    assert h==pytest.approx(heat,rel=1e-12)
    assert np.array_equal(q,[1.,1.+1e-10,1.2,1.3,-.4,.6,-1.])

def test_large_difficult_component_remains_fail_closed():
    n=33;rng=np.random.default_rng(9);q=rng.uniform(.8,1.3,n);q[1]=q[0]+1e-10;g=np.zeros(n);g[0]=.2
    with pytest.raises(ValueError,match="outside small fallback"):
        advance_passive_charge(q,np.ones(n),csr_matrix(chain(n)),g,.1)

def test_too_many_difficult_components_remain_fail_closed():
    B=block_diag([chain(4)]*33,format='csr');q=np.tile([1.,1.+1e-10,1.2,1.3],33);g=np.tile([.2,0.,0.,0.],33)
    with pytest.raises(ValueError,match="outside small fallback"):
        advance_passive_charge(q,np.ones(len(q)),B,g,.1)

def test_caller_decimal_context_does_not_change_physics():
    from decimal import localcontext, ROUND_FLOOR, Inexact
    B=csr_matrix(chain(4));q=[1.,1.+1e-10,1.2,1.3];g=[.2,0.,0.,0.]
    x,h=advance_passive_charge(q,np.ones(4),B,g,.1)
    with localcontext() as c:
        c.prec=4;c.rounding=ROUND_FLOOR;c.Emax=10;c.Emin=-10;c.traps[Inexact]=True
        y,k=advance_passive_charge(q,np.ones(4),B,g,.1)
    np.testing.assert_array_equal(x,y);assert h==k

def test_small_component_total_work_budget_remains_bounded():
    rng=np.random.default_rng(12);n=32;q=rng.uniform(.8,1.3,n);q[1]=q[0]+1e-10
    g=np.zeros(n);g[0]=.2
    B=block_diag([chain(n)]*5,format='csr')
    with pytest.raises(ValueError,match="outside small fallback"):
        advance_passive_charge(np.tile(q,5),np.ones(5*n),B,np.tile(g,5),.1)
