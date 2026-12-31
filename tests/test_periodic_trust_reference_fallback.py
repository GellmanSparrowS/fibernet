"""Instrument hierarchy admission and fallback dispatch, not numerical AMG."""
from types import SimpleNamespace, ModuleType
import sys
import numpy as np
import pytest
from scipy.sparse import eye
from scipy.sparse.linalg import LinearOperator

@pytest.mark.parametrize('first,second,preselected,expected,passes',[
    (2.,2.,False,1,True),(6.,2.,False,2,True),(6.,6.,False,2,False),
    (6.,2.,True,1,False)])
def test_periodic_reference_fallback_bounded(monkeypatch,first,second,preselected,expected,passes):
    # This is an instrumented dispatch regression, not a native AMG test.
    # Preserve core-only support and do not require an optional provider.
    pyamg = ModuleType("pyamg")
    monkeypatch.setitem(sys.modules, "pyamg", pyamg)
    from fibernet.sim import _ge_trust_region as mod
    n=12; calls=[]; spatial=[]
    cell=SimpleNamespace(n=n,evaluate=lambda *a:(None,None,None,eye(n,format='csr')),
        _amg_modes=lambda d:None,_uses_periodic_block_coordinates=lambda:True,
        _uses_compatible_block_coordinates=lambda:True)
    monkeypatch.setattr(mod,'_SPATIAL_REFERENCE_MIN_COORDINATES',0 if preselected else 400000)
    def agg(c,A,limit):
        assert limit==28_000_000;spatial.append(limit);return eye(n,format='csr'),n
    monkeypatch.setattr(mod,'_spatial_reference_aggregation',agg)
    def factory(*a,**kw):
        calls.append(kw)
        c=first if len(calls)==1 else second
        return SimpleNamespace(levels=[SimpleNamespace(A=SimpleNamespace(nnz=n))],operator_complexity=lambda:c,
            aspreconditioner=lambda **k:LinearOperator((n,n),matvec=lambda x:x))
    monkeypatch.setattr(pyamg,'smoothed_aggregation_solver',factory,raising=False)
    if passes:
        d,p=mod._reference_preconditioner(cell,np.asarray);np.testing.assert_array_equal(p@d,d)
    else:
        with pytest.raises(ValueError,match='resource limit'):mod._reference_preconditioner(cell,np.asarray)
    assert len(calls)==expected
    assert len(spatial)==int(preselected or first>5 and not preselected)
    if expected==2:assert 'aggregate' not in calls[0] and 'aggregate' in calls[1]

def test_periodic_fallback_spatial_preallocation_limit_not_relaxed(monkeypatch):
    # This is an instrumented dispatch regression, not a native AMG test.
    # Preserve core-only support and do not require an optional provider.
    pyamg = ModuleType("pyamg")
    monkeypatch.setitem(sys.modules, "pyamg", pyamg)
    from fibernet.sim import _ge_trust_region as mod
    n=12;calls=[]
    cell=SimpleNamespace(n=n,evaluate=lambda *a:(None,None,None,eye(n,format='csr')),
        _amg_modes=lambda d:None,_uses_periodic_block_coordinates=lambda:True,
        _uses_compatible_block_coordinates=lambda:True)
    def factory(*a,**kw):
        calls.append(kw);return SimpleNamespace(levels=[SimpleNamespace(A=SimpleNamespace(nnz=28_000_001))],operator_complexity=lambda:2.)
    def reject(c,A,limit):assert limit==28_000_000;raise ValueError('spatial reference preconditioner first-level resource bound')
    monkeypatch.setattr(pyamg,'smoothed_aggregation_solver',factory,raising=False);monkeypatch.setattr(mod,'_spatial_reference_aggregation',reject)
    with pytest.raises(ValueError,match='first-level resource bound'):mod._reference_preconditioner(cell,np.asarray)
    assert len(calls)==1
