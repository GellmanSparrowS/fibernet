"""Same binary64 roundoff budgets, including the scalar fallback contract."""
import math
import struct

import numpy as np
import pytest

from fibernet import StructureGraph
from fibernet.sim import linear_transport as el
from fibernet.sim import _transport_roundoff as fast
from fibernet.sim._roundoff import upper_sum, upper_product, evaluation_ulp


def scalar(conn, g, v, dv, q, rtol, atol):
    u = np.finfo(float).eps / 2
    result = []
    for i in range(len(v)):
        ids = np.flatnonzero(np.any(conn == i, axis=1))
        local = upper_sum(upper_product(float(g[j]), upper_sum(abs(float(v[k])) for k in conn[j])) for j in ids)
        solve = upper_product(32 * np.finfo(float).eps, local)
        ku = upper_product(len(ids), u)
        gamma = math.nextafter(ku / math.nextafter(1-ku, -math.inf), math.inf) if ku else 0.
        current = upper_sum(abs(float(q[j])) for j in ids)
        evaluate = upper_sum(upper_sum([upper_product(float(g[j]), evaluation_ulp(dv[j])), evaluation_ulp(q[j])]) if g[j] else 0. for j in ids)
        evaluate = upper_sum([evaluate, upper_product(gamma, current)])
        result.append((upper_sum([atol, upper_product(rtol, current), solve, evaluate]), solve, evaluate))
    return np.asarray(result).T


@pytest.mark.parametrize("seed", range(10))
def test_random_multigraph_bitwise(seed):
    rng = np.random.default_rng(seed)
    n, e = 60, 500
    a = rng.integers(n-1, size=e)
    b = (a + rng.integers(1, n-1, size=e)) % (n-1)
    conn = np.column_stack((a,b)).astype(np.int64)
    v = rng.choice([-1.,1.], size=n) * 10. ** rng.uniform(-30,30,n)
    v[0], v[1], v[-1] = 0., -0., 1e80
    g = 10. ** rng.uniform(-35,35,e)
    g[::7] = 0.
    dv = v[a]-v[b]
    q = g*dv
    rtol, atol = (0., 1e-80) if seed%2 else (1e-12, 0.)
    expected = scalar(conn,g,v,dv,q,rtol,atol)
    out = fast.finite_roundoff_budgets(conn,g,v,dv,q,rtol,atol)
    np.testing.assert_array_equal(out.view(np.uint64),expected.view(np.uint64))


def test_domain_and_empty_edges():
    conn = np.array([[0,1],[1,0],[1,2]], dtype=np.int64)
    v = np.array([0., -0., 1e-80, 1e80])
    g = np.array([1e80, 0., 1.])
    dv = v[conn[:,0]]-v[conn[:,1]]
    q = g*dv
    expected=scalar(conn,g,v,dv,q,1e-80,1e-80)
    out=fast.finite_roundoff_budgets(conn,g,v,dv,q,1e-80,1e-80)
    np.testing.assert_array_equal(out.view(np.uint64),expected.view(np.uint64))
    for value in (1e-81,1e81, float("inf"), float("nan"),
                  struct.unpack(">d", bytes.fromhex("0000000000000001"))[0]):
        bad = v.copy()
        bad[-1] = value
        assert fast.finite_roundoff_budgets(conn,g,bad,dv,q,1e-10,0.) is None
    conn=np.empty((0,2),dtype=np.int64)
    blank=np.empty(0,dtype=np.float64)
    out=fast.finite_roundoff_budgets(conn,blank,v,blank,blank,0.,0.)
    np.testing.assert_array_equal(out, np.zeros((3,len(v))))


def test_owner_fast_path_and_scalar_fallback(monkeypatch):
    # Enough ordinary active and zero edges to cross the internal size gate;
    # preserve stable IDs, independent components, duplicate/reversed links.
    n=1025
    x=np.column_stack((np.arange(n), np.zeros((n,2))))
    a=np.repeat(np.arange(n-2),17)
    b=a+1
    conn=np.column_stack((a,b))
    conn[::3]=conn[::3,::-1]
    ids=np.arange(n,dtype=np.int64)+2**54
    edgeids=np.arange(len(conn),dtype=np.int64)+2**55
    graph=StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=int(i),position=p) for i,p in zip(ids,x)],
        edges=[dict(id=int(e),node_i=int(ids[a]),node_j=int(ids[b]),radius=.1)
               for e,(a,b) in zip(edgeids,conn)]))
    g=dict(zip(map(int,edgeids),np.where(np.arange(len(conn))%7,1.,0.)))
    fixed={int(ids[0]):1.,int(ids[-2]):-.5,int(ids[-1]):0.}
    calls=[]
    fn=fast.finite_roundoff_budgets
    def record(*a):
        out=fn(*a)
        calls.append(out is not None)
        return out
    monkeypatch.setattr(fast,"finite_roundoff_budgets",record)
    actual=el.solve_linear_transport(graph,g,fixed,length_unit='m')
    assert calls==[True]
    monkeypatch.setattr(fast,"finite_roundoff_budgets",lambda *a: None)
    scalar_result=el.solve_linear_transport(graph,g,fixed,length_unit='m')
    assert actual.to_dict()==scalar_result.to_dict()
    def fail(*a):
        raise ArithmeticError("test vector failure")
    monkeypatch.setattr(fast,"finite_roundoff_budgets",fail)
    assert el.solve_linear_transport(graph,g,fixed,length_unit='m').to_dict()==scalar_result.to_dict()


@pytest.mark.parametrize("seed", range(6))
def test_node_blocks_preserve_vector_scalar_and_domain(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    n, e = 51, 800
    a = rng.integers(0, n - 1, e)
    b = (a + rng.integers(1, n - 1, e)) % (n - 1)
    conn = np.c_[a, b].astype(np.int64)
    v = rng.normal(size=n)
    v[0], v[-1] = -0., 0.
    g = np.exp(rng.uniform(-8, 8, e))
    g[::7] = 0.
    dv = v[a] - v[b]
    q = g * dv
    expect = fast.finite_roundoff_budgets(conn, g, v, dv, q, 1e-10, 0.)
    monkeypatch.setattr(fast, "_VECTOR_EDGE_LIMIT", 100)
    monkeypatch.setattr(fast, "_NODE_BLOCK_SIZE", 3)
    got = fast.finite_roundoff_budgets(conn, g, v, dv, q, 1e-10, 0.)
    np.testing.assert_array_equal(got.view(np.uint64), expect.view(np.uint64))
    np.testing.assert_array_equal(got.view(np.uint64),
                                  scalar(conn, g, v, dv, q, 1e-10, 0.).view(np.uint64))
    bad = v.copy()
    bad[0] = 1e-81
    assert fast.finite_roundoff_budgets(conn, g, bad, dv, q, 1e-10, 0.) is None
    monkeypatch.setattr(fast, "_NODE_BLOCK_EDGE_LIMIT", 500)
    assert fast.finite_roundoff_budgets(conn, g, v, dv, q, 1e-10, 0.) is None
