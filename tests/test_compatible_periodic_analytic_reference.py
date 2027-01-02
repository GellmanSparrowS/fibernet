"""Analytic reference is exact only for an identically zero native state."""
import importlib.util
import numpy as np
import pytest
pytestmark=pytest.mark.skipif(not importlib.util.find_spec("torch") or not importlib.util.find_spec("pyamg"),
                             reason="optional compatible CPU/AMG providers")
def test_reference_local_matches_two_independent_native_ADs():
    from scipy.spatial.transform import Rotation
    from fibernet.sim import _compatible_periodic_geometrically_exact as m
    rng=np.random.default_rng(915)
    R=Rotation.random(32,random_state=rng).as_matrix()
    d=R[:,:,0]*np.geomspace(1e-3,1e3,32)[:,None]
    K=10**rng.uniform(-3,3,(32,6))
    args=(m._tensor(np.zeros((32,12))),m._tensor(d),m._tensor(R),m._tensor(K),m._tensor(np.zeros((3,3))))
    H,(g,e)=m._ELASTIC_REFERENCE_EGH(*args[1:4])
    for ref in (m._ELASTIC_EGH,m._ELASTIC_EGH_REFERENCE):
        H0,(g0,e0)=ref(*args)
        err=np.linalg.norm((H-H0).numpy(),axis=(1,2))/np.linalg.norm(H0.numpy(),axis=(1,2))
        assert np.max(err)<1e-12
        np.testing.assert_array_equal(g.numpy(),g0.numpy());np.testing.assert_array_equal(e.numpy(),e0.numpy())
def test_stored_native_near_axis_frame_is_not_assumed_orthogonal():
    from fibernet.sim import _compatible_periodic_geometrically_exact as m
    from fibernet.sim._ge_frame_common import frame
    # The native near-axis Gram-Schmidt frame is legitimately not exactly
    # orthogonal after rounding: the stored frame, not an ideal one, is used.
    rng=np.random.default_rng(214)
    d=np.vstack(([1.,1.155254012283418e-8,8.433354289668951e-9],
                 np.c_[np.ones(64),rng.uniform(1e-9,1e-6,(64,2))]))
    R=np.stack([frame(v)[0] for v in d])
    assert np.max(np.linalg.norm(R.transpose(0,2,1)@R-np.eye(3),axis=(1,2)))>1e-9
    K=10**rng.uniform(-2,2,(len(d),6))
    args=(m._tensor(np.zeros((len(d),12))),m._tensor(d),m._tensor(R),m._tensor(K),m._tensor(np.zeros((3,3))))
    H,(g,e)=m._ELASTIC_REFERENCE_EGH(*args[1:4])
    for ref in (m._ELASTIC_EGH,m._ELASTIC_EGH_REFERENCE):
        H0,(g0,e0)=ref(*args)
        relative=np.linalg.norm((H-H0).numpy(),axis=(1,2))/np.linalg.norm(H0.numpy(),axis=(1,2))
        assert np.max(relative)<1e-12
        np.testing.assert_array_equal(g.numpy(),g0.numpy());np.testing.assert_array_equal(e.numpy(),e0.numpy())

@pytest.mark.parametrize("formulation",["screw","timoshenko_consistent"])
def test_reference_dispatch_only_for_exact_zero_and_matches_native(formulation,monkeypatch):
    from test_compatible_periodic_iterative import _data
    from fibernet.sim import _compatible_periodic_geometrically_exact as m
    d=_data();c=m._Cell(d,chunk_size=16,iterative=True,shear_formulation=formulation)
    direct=m._Cell(d,shear_formulation=formulation)
    x=np.zeros(c.n);zero=m._tensor(np.zeros((3,3)))
    original=m._ELASTIC_REFERENCE_EGH;seen=[]
    def tracked(*a):
        seen.append(1);return original(*a)
    monkeypatch.setattr(m,"_ELASTIC_REFERENCE_EGH",tracked)
    e,g,r,H=c.evaluate(x,zero,True);ed,gd,rd,Hd=direct.evaluate(x,zero,True)
    assert seen and e==ed==0 and r==rd==0
    np.testing.assert_array_equal(g,gd)
    np.testing.assert_allclose(H.toarray(),Hd.toarray(),rtol=1e-11,atol=1e-12)
    seen.clear();x[3]=1e-15;c.evaluate(x,zero,True);assert not seen
    x[3]=0.;macro=np.zeros((3,3));macro[0,0]=1e-15;c.evaluate(x,m._tensor(macro),True);assert not seen
    # Invalid private evaluator inputs must not bypass original AD shape
    # and dtype failures just because all provided entries are zero.
    with pytest.raises((RuntimeError,ValueError)):
        c.evaluate(x,m._tensor(np.zeros(2)),True)
    assert not seen
    with pytest.raises((RuntimeError,ValueError)):
        c.evaluate(x,m._tensor(np.zeros((3,3))).float(),True)
    assert not seen
