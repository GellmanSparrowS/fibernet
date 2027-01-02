import numpy as np
import pytest
from scipy.sparse import csr_matrix, coo_matrix
from fibernet.sim._charge_relaxation import advance_passive_charge

def test_sparse_matches_dense():
    rng = np.random.default_rng(20270102)
    for _ in range(20):
        n=12
        B=np.triu(rng.uniform(.1,1.,(n,n))*(rng.random((n,n))<.3),1);B=B+B.T
        a=rng.uniform(.3,2,n);g=np.where(rng.random(n)<.2,.25,0.);q=rng.normal(size=n);dt=10**rng.uniform(-8,0)
        x,h=advance_passive_charge(q,a,csr_matrix(B),g,dt)
        y,k=advance_passive_charge(q,np.diag(a),B,g,dt)
        np.testing.assert_allclose(x,y,rtol=1e-11,atol=1e-11)
        assert h==pytest.approx(k,rel=1e-9,abs=0.)

def test_sparse_short_and_floating():
    x,h=advance_passive_charge([1.],[1.],csr_matrix((1,1)),[1.],1e-20)
    assert x[0]==1 and h==pytest.approx(1e-20,rel=1e-13,abs=0.)
    x,h=advance_passive_charge([.8,.2],[1.,4.],csr_matrix([[0.,.13],[.13,0.]]),[0.,0.],1e9)
    np.testing.assert_array_equal(x,[.8,.2]);assert h==0.
    x,h=advance_passive_charge([1.,-1.,3.],[1.,1.,2.],csr_matrix([[0.,.2,0.],[.2,0.,0.],[0.,0.,0.]]),[0.,0.,0.],.5)
    assert x[2]==3. and abs(x[0]+x[1])<1e-13 and h>0.

@pytest.mark.parametrize("branches,ainv,ground,dt",[
    (csr_matrix([[0.,1.],[0.,0.]]),[1.,1.],[0.,0.],1.),
    (csr_matrix([[0.,-1.],[-1.,0.]]),[1.,1.],[0.,0.],1.),
    (csr_matrix(np.eye(2)),[1.,1.],[0.,0.],1.),
    (coo_matrix([[0.,1.],[1.,0.]]),[1.,1.],[0.,0.],1.),
    (csr_matrix((2,2)),np.eye(2),[0.,0.],1.),
    (csr_matrix((2,2)),[1.,1.],[1.,1e-20],1.),
    (csr_matrix((2,2)),[1.,1.],[1.,1.],1e9),
])
def test_sparse_rejects_unresolved(branches,ainv,ground,dt):
    with pytest.raises(ValueError):advance_passive_charge([1.,-1.],ainv,branches,ground,dt)

def test_sparse_subnormal_and_mixed_components():
    with pytest.raises(ValueError,match="unresolved|below resolved"):
        advance_passive_charge([1e100],[1.],csr_matrix((1,1)),[1e-150],1e-175)
    with pytest.raises(ValueError,match="unresolved"):
        advance_passive_charge([1e-200],[1.],csr_matrix((1,1)),[1e-150],1e100)
    B=csr_matrix([[0.,.2,0.,0.],[.2,0.,0.,0.],[0.,0.,0.,.3],[0.,0.,.3,0.]])
    q=np.array([1e10,-1e10,1e-10,-1e-10])
    a=np.array([1.,1.1,.9,1.2])
    x,h=advance_passive_charge(q,a,B,np.zeros(4),.4)
    y,k=advance_passive_charge(q,np.diag(a),B.toarray(),np.zeros(4),.4)
    np.testing.assert_allclose(x,y,rtol=1e-11,atol=0.)
    assert abs(x[:2].sum())<1e-5 and abs(x[2:].sum())<1e-25

def test_sparse_rejects_mutated_csr_and_masks():
    b=csr_matrix([[0.,1.],[1.,0.]])
    assert b.has_canonical_format
    b.indices[0]=3
    with pytest.raises(ValueError,match="CSR"):advance_passive_charge([1.,-1.],[1.,1.],b,[0.,0.],1.)
    b=csr_matrix([[0.,1.],[1.,0.]])
    with pytest.raises(ValueError,match="unmasked"):
        advance_passive_charge(np.ma.array([1.,-1.],mask=[True,False]),[1.,1.],b,[0.,0.],1.)

def test_sparse_rejects_lost_small_component():
    B=csr_matrix([[0.,1.,0.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.],[0.,0.,1.,0.]])
    with pytest.raises(ValueError,match="unresolved"):
        advance_passive_charge([1e150,-1e150,1e-180,-1e-180],[1.,1.,1.,1.],B,[0.,0.,0.,0.],1.)
    # Positive, representable heat in each component but vastly different rates
    # of charge change; both components must be checked separately.
    q=np.array([1.,1.+1e-12,1e-10,-1e-10])
    x,h=advance_passive_charge(q,np.ones(4),B,np.zeros(4),.3)
    expected=np.array([1.+.5e-12*(1-np.exp(-.6)),1.+.5e-12*(1+np.exp(-.6)),1e-10*np.exp(-.6),-1e-10*np.exp(-.6)])
    np.testing.assert_allclose(x,expected,rtol=1e-12,atol=1e-25)
    assert h>0

def test_exact_near_equipotential_product_difference():
    B=csr_matrix([[0.,1.],[1.,0.]])
    a=np.array([1.+2.**-27,1.]);q=np.array([1.-2.**-27,1.]);dt=.1
    z,h=advance_passive_charge(q,a,B,np.zeros(2),dt)
    vdiff=-2.**-54
    lam=a.sum()
    expected=vdiff**2*(-np.expm1(-2*lam*dt))/(2*lam)
    assert h==pytest.approx(expected,rel=1e-10,abs=0.)
    np.testing.assert_array_equal(z,q)

def test_masked_internal_CSR_indices_rejected():
    b=csr_matrix([[0.,1.],[1.,0.]])
    b.indices=np.ma.array(b.indices,mask=[True,False])
    with pytest.raises(ValueError,match="CSR"):
        advance_passive_charge([1.,-1.],[1.,1.],b,[0.,0.],1.)

def test_star_cancellation_all_permutations():
    from itertools import permutations
    B=np.zeros((4,4));B[0,1:]=B[1:,0]=1
    for values in ([0.,1e16,-1e16,1.],[0.,1e15,-1e15,1.]):
        for perm in permutations(range(4)):
            idx=np.array(perm)
            with pytest.raises(ValueError,match="unresolved"):
                advance_passive_charge(np.asarray(values)[idx],np.ones(4),csr_matrix(B[np.ix_(idx,idx)]),np.zeros(4),.1)
    q,h=advance_passive_charge([0.,1e4,-1e4,1.],np.ones(4),csr_matrix(B),np.zeros(4),.1)
    assert q[0]==pytest.approx(-.25*np.expm1(-.4),rel=1e-9)

@pytest.mark.parametrize("p",[48,46,40,28])
def test_compensated_product_difference_near_tie(p):
    from fractions import Fraction
    a=np.array([1.+2.**-27,1.]);q=np.array([1.-2.**-27+2.**-p,1.]);B=csr_matrix([[0.,1.],[1.,0.]])
    d=float(Fraction(float(a[0]))*Fraction(float(q[0]))-1);dt=.1;lam=a.sum()
    expected=d*d*(-np.expm1(-2*lam*dt))/(2*lam)
    _,heat=advance_passive_charge(q,a,B,np.zeros(2),dt)
    assert heat==pytest.approx(expected,rel=1e-9,abs=0.)

@pytest.mark.parametrize("mode",["gradient","alternating"])
def test_large_normal_chain_fast_exact_cancel(mode):
    n=120003;i=np.arange(n-1);B=coo_matrix((np.ones(2*(n-1)),(np.r_[i,i+1],np.r_[i+1,i])),shape=(n,n)).tocsr()
    q=np.arange(n,dtype=float) if mode=="gradient" else 1.+1e-10*(np.arange(n)%2)
    z,h=advance_passive_charge(q,np.ones(n),B,np.zeros(n),.1)
    assert np.isfinite(z).all() and h>0 and abs(z.sum()-q.sum())<1e-10*max(abs(q.sum()),1.)
