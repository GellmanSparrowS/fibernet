# SPDX-License-Identifier: MIT
"""Check zero-winding Euler orientation in a connected, all-even quotient graph.

The signed incidence balances arrivals and departures; the signed image
shifts must sum to zero. Reversing a shift does not change its parity, so an
odd component of the sum of stored shifts exactly rules out zero winding. Even
parity alone is not enough. If needed, SciPy >= 1.9 searches for a feasible
orientation which is then checked in integers; numerical infeasibility is
not an exact certificate. Coordinates do not enter this topology check.
This is not a machine path, G-code, or automatic topology repair.
"""
from collections import defaultdict
from collections.abc import Mapping
from numbers import Integral
import numpy as np
from scipy.sparse import coo_matrix
from fibernet.core.structure_graph import StructureGraph


def solve_zero_winding(graph, image_shift, *, time_limit=3.):
    if type(graph) is not StructureGraph or graph.dimension!=3:raise TypeError('ordinary 3D graph required')
    if not (1<=len(graph.nodes)<=256 and 1<=len(graph.edges)<=256):raise ValueError('bounded orientation fixture')
    if isinstance(time_limit,(bool,np.bool_)) or not isinstance(time_limit,(int,float,np.floating)) or not 0<time_limit<=30 or not np.isfinite(time_limit):
        raise ValueError('bounded positive solve time')
    if not isinstance(image_shift,Mapping):raise TypeError('explicit image shift mapping required')
    shifts={}
    for key,value in image_shift.items():
        if not isinstance(key,Integral) or isinstance(key,(bool,np.bool_)) or int(key) not in graph.edges:
            raise ValueError('unknown edge ID')
        if np.ma.isMaskedArray(value):raise ValueError('masked shift')
        try:s=tuple(value)
        except TypeError as exc:raise ValueError('expected integer image triple') from exc
        if len(s)!=3 or any(not isinstance(x,Integral) or isinstance(x,(bool,np.bool_)) or abs(int(x))>16 for x in s):
            raise ValueError('bounded integer image triples')
        shifts[int(key)]=tuple(map(int,s))
    nodes=tuple(sorted(graph.nodes));ids=tuple(sorted(graph.edges));index={n:i for i,n in enumerate(nodes)};m=len(ids);n=len(nodes)
    B=np.zeros((n,m),dtype=np.int64); S=np.zeros((3,m),dtype=np.int64); adj=defaultdict(set)
    degree=np.zeros(n,dtype=np.int64)
    for j,eid in enumerate(ids):
        e=graph.edges[eid];u,v=index[e.node_i],index[e.node_j]
        if u==v:raise ValueError('self-loop orientation outside this pilot')
        B[u,j]=-1;B[v,j]=1;degree[u]+=1;degree[v]+=1;S[:,j]=shifts.get(eid,(0,0,0))
        adj[u].add(v);adj[v].add(u)
    seen={0};stack=[0]
    while stack:
        u=stack.pop()
        for v in adj[u]-seen:seen.add(v);stack.append(v)
    if len(seen)!=n or np.any(degree%2):raise ValueError('connected all-even quotient graph required')
    total=S.sum(axis=1)
    if np.any(total%2):
        return dict(status='exact_odd_winding_obstruction',parity=tuple(int(x) for x in total%2))
    # milp is optional for this example (the core supports older SciPy).
    try:
        from scipy.optimize import milp, Bounds, LinearConstraint
    except ImportError as exc:
        raise ImportError('orientation search requires SciPy >= 1.9; parity obstruction does not') from exc
    A=np.vstack((B,S));rhs=A.sum(axis=1)
    if np.any(rhs%2):raise ArithmeticError('all-even parity identity violated')
    rhs=rhs//2
    result=milp(c=np.zeros(m),integrality=np.ones(m),bounds=Bounds(0.,1.),
                constraints=LinearConstraint(coo_matrix(A),rhs,rhs),
                options={'time_limit':float(time_limit)})
    if result.x is None:
        return dict(status='numerical_infeasible' if result.status==2 else 'unresolved',solver_status=int(result.status))
    candidate=np.asarray(result.x)
    if candidate.shape!=(m,) or candidate.dtype.kind not in "fiu" or not np.isfinite(candidate).all() or np.any(candidate<-1e-7) or np.any(candidate>1+1e-7):
        return dict(status='unresolved_integrality',solver_status=int(result.status))
    x=np.rint(candidate).astype(np.int64)
    if np.max(abs(candidate-x))>1e-7 or np.any((x<0)|(x>1)):
        return dict(status='unresolved_integrality',solver_status=int(result.status))
    sig=2*x-1
    if np.any(B@sig) or np.any(S@sig):
        return dict(status='unresolved_exact_constraint',solver_status=int(result.status))
    outgoing=defaultdict(list)
    for eid,s in zip(ids,sig):
        e=graph.edges[eid];u,v=(e.node_i,e.node_j) if s==1 else (e.node_j,e.node_i)
        outgoing[u].append((v,eid,int(s)))
    # Exact directed Hierholzer using the certified balanced orientation.
    stack=[(nodes[0],None)];ordered=[]
    while stack:
        u,inc=stack[-1]
        if outgoing[u]:
            v,eid,s=outgoing[u].pop();stack.append((v,(eid,s)))
        else:ordered.append(stack.pop())
    result_nodes=tuple(u for u,_ in ordered[::-1]); steps=tuple(inc for _,inc in ordered[::-1][1:])
    if len(steps)!=m or set(eid for eid,s in steps)!=set(ids) or result_nodes[0]!=result_nodes[-1]:
        raise ArithmeticError('directed balanced traversal failed')
    winding=[0,0,0]
    for i,(eid,sig_) in enumerate(steps):
        e=graph.edges[eid];u,v=(e.node_i,e.node_j) if sig_==1 else (e.node_j,e.node_i)
        if (u,v)!=(result_nodes[i],result_nodes[i+1]):raise ArithmeticError('directed incidence failure')
        winding=[w+sig_*q for w,q in zip(winding,shifts.get(eid,(0,0,0)))]
    if any(winding):raise ArithmeticError('directed traversal lost zero winding')
    return dict(status='exact_feasible_orientation',stable_edge_ids=tuple(e for e,_ in steps),directions=tuple(s for _,s in steps),stable_node_ids=result_nodes,winding=tuple(winding))


def main():
    """Two synthetic parity and feasibility controls, with no geometry export."""
    import json

    points = [(0.,0.,0.),(.6,0.,0.),(.25,.5,0.),(-.6,0.,0.),(-.25,-.5,0.)]
    graph = StructureGraph(dimension=3)
    ids = [graph.add_node(p, merge=False) for p in points]
    edges = [graph.add_edge(ids[a], ids[b], radius=.01)
             for a,b in ((0,1),(1,2),(2,0),(0,3),(3,4),(4,0))]
    cases = (("odd_parity", (1, 0)), ("zero_winding_possible", (2, 2)),
             ("even_parity_not_sufficient", (2, 4)))
    for name, (p,q) in cases:
        try:
            result = solve_zero_winding(
                graph, {edges[2]:(p,0,0), edges[5]:(q,0,0)})
        except ImportError as exc:
            result = {"status":"solver_unavailable", "reason":str(exc)}
        print(json.dumps({"case":name, **result}, allow_nan=False))


if __name__ == "__main__":
    main()
