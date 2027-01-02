"""Station-Jacobian reuse must preserve physical endpoint ordering and values."""
import importlib.util
import numpy as np
import pytest
pytestmark=pytest.mark.skipif(not importlib.util.find_spec("torch") or not importlib.util.find_spec("pyamg"),
                             reason="optional compatible CPU/AMG providers")
def test_periodic_station_jacobian_exact_and_once_per_station(monkeypatch):
 from test_compatible_periodic_iterative import _data
 from fibernet.sim import _compatible_periodic_geometrically_exact as m
 d=_data();c=m._Cell(d,chunk_size=16,iterative=True,shear_formulation='timoshenko_consistent')
 macro=m._tensor(d.macro_gradient)
 # Obtain a balanced native state so the physical acceptance gates remain in place.
 q,_,_,_,_,_,_=c.equilibrium(np.zeros(c.n),macro)
 ref=c._physical_equilibrium_diagnostics(q,macro)
 original=m.left_jacobian;calls=[]
 def counted(w):
  calls.append(1);return original(w)
 monkeypatch.setattr(m,'left_jacobian',counted)
 got=c._physical_equilibrium_diagnostics(q,macro)
 assert len(calls)==c.groups and len(calls)<2*len(c.pairs)
 for a,b in zip(ref,got):np.testing.assert_array_equal(a,b)
 # The actual matrix per endpoint is bitwise identical to the previous scalar order.
 old=np.array([original(w).T for w in c.q_full(q)[c.owner[c.pairs],3:].reshape(-1,3)])
 new=np.array([original(w).T for w in c.q_full(q)[:,3:]])[c.owner[c.pairs]].reshape(-1,3,3)
 np.testing.assert_array_equal(new,old)
def test_scalar_chart_reuse_at_zero_near_branch_and_nonzero():
 from fibernet.sim._geometric_reference import left_jacobian
 rng=np.random.default_rng(823);axes=rng.normal(size=(128,3));axes/=np.linalg.norm(axes,axis=1)[:,None]
 values=np.r_[0,1e-10,1e-4-1e-15,1e-4,1e-4+1e-15,np.geomspace(1e-5,1.29,123)]
 rv=axes*values[:,None];edges=rng.integers(0,len(rv),(2000,2))
 old=np.array([left_jacobian(w).T for w in rv[edges].reshape(-1,3)])
 new=np.array([left_jacobian(w).T for w in rv])[edges].reshape(-1,3,3)
 np.testing.assert_array_equal(old,new)
