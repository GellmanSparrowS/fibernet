"""Bounded exact combinatorial transition-system search on a periodic quotient graph.

Angle classification is a floating geometric diagnostic with uncertainty margin.
A closed edge-once traversal is not a qualified toolpath or curvature guarantee.
The cell columns are lattice vectors; shift rebase is s + k_start - k_end.
If requested, zero winding is required for every closed component, not just
the sum of all component windings. Enumeration is exact only for the selected
combinatorial pairing relations, conditional on numerical angle classification.
"""
from itertools import product
from collections.abc import Mapping
from numbers import Integral,Real
from fractions import Fraction
import math
import numpy as np
from fibernet.core.structure_graph import StructureGraph

def matchings(edges,allowed):
    if not edges:
        yield ()
        return
    a=edges[0]
    for j in range(1,len(edges)):
        b=edges[j]
        if tuple(sorted((a,b))) in allowed:
            for rest in matchings(edges[1:j]+edges[j+1:],allowed):
                yield ((a,b),)+rest

def follow(graph,pairs,shifts):
    transitions={}
    for node,local in pairs:
        for a,b in local:
            transitions[node,a]=b;transitions[node,b]=a
    if len(transitions)!=2*len(graph.edges):raise ArithmeticError('incomplete transition pairing')
    unused=set(graph.edges);cycles=[]
    while unused:
        start_edge=min(unused); start_node=graph.edges[start_edge].node_i
        n=start_node;eid=start_edge;route=[];nodes=[n];w=[0,0,0]
        while True:
            if eid not in unused:raise ArithmeticError('transition circuit repeated edge')
            e=graph.edges[eid];a,b=e.node_i,e.node_j
            if n==a:dest=b;sig=1
            elif n==b:dest=a;sig=-1
            else:raise ArithmeticError('transition incidence')
            unused.remove(eid);route.append((eid,sig));nodes.append(dest)
            w=[d+sig*x for d,x in zip(w,shifts.get(eid,(0,0,0)))]
            n,eid=dest,transitions[dest,eid]
            if n==start_node and eid==start_edge:break
        cycles.append(dict(edge_steps=tuple(route),nodes=tuple(nodes),winding=tuple(w)))
    return cycles

def search(graph, *, max_turn_degrees, image_shift=None, cell=None, max_states=10000, max_edge_visits=1_000_000, require_zero_winding=False):
    if type(graph) is not StructureGraph or graph.dimension!=3 or not (1<=len(graph.nodes)<=256 and 1<=len(graph.edges)<=512):
        raise ValueError('bounded ordinary 3D graph required')
    if not isinstance(max_turn_degrees,Real) or isinstance(max_turn_degrees,(bool,np.bool_)) or not 0<max_turn_degrees<180:
        raise ValueError('turn angle must be strictly between 0 and 180 degrees')
    max_turn_degrees=float(max_turn_degrees)
    if not np.isfinite(max_turn_degrees) or not 0<max_turn_degrees<180:
        raise ValueError('unrepresentable turn angle')
    if (type(max_states)!=int or not 1<=max_states<=100000 or type(max_edge_visits)!=int
            or not 1<=max_edge_visits<=10_000_000 or type(require_zero_winding)!=bool):
        raise ValueError('bounded combinatorial search budget required')
    if image_shift is None:image_shift={}
    if not isinstance(image_shift,Mapping):raise TypeError('image shift mapping required')
    shifts={}
    for k,v in image_shift.items():
        if not isinstance(k,Integral) or isinstance(k,(bool,np.bool_)) or int(k) not in graph.edges or np.ma.isMaskedArray(v):
            raise ValueError('invalid stable edge shift')
        try:s=tuple(v)
        except TypeError as exc:raise ValueError('invalid shift') from exc
        if len(s)!=3 or any(not isinstance(t,Integral) or isinstance(t,(bool,np.bool_)) or abs(int(t))>16 for t in s):
            raise ValueError('bounded exact integer image shifts')
        shifts[int(k)]=tuple(map(int,s))
    if cell is None:
        if any(any(s) for s in shifts.values()):raise ValueError('nonzero shifts require lattice')
        A=np.zeros((3,3))
    else:
        if np.ma.isMaskedArray(cell):raise ValueError('masked cell')
        if isinstance(cell,(tuple,list)):
            if len(cell)!=3 or any(not isinstance(row,(tuple,list,np.ndarray)) or np.ma.isMaskedArray(row) or np.shape(row)!=(3,) for row in cell):
                raise ValueError('expected 3x3 cell')
            if any(np.ma.isMaskedArray(x) for row in cell for x in row):raise ValueError('masked cell')
        raw=np.asarray(cell,dtype=object)
        if raw.shape!=(3,3) or any(not isinstance(x,Real) or isinstance(x,(bool,np.bool_)) or np.ma.isMaskedArray(x) for x in raw.flat):
            raise ValueError('real cell required')
        try:A=np.asarray(raw,float)
        except (TypeError,ValueError,OverflowError) as exc:raise ValueError('unrepresentable cell') from exc
        if not np.isfinite(A).all() or not np.any(A):raise ValueError('unresolved cell')
        B=A/np.max(abs(A))
        try:det=np.linalg.det(B);cond=np.linalg.cond(B)
        except np.linalg.LinAlgError as exc:raise ValueError('unresolved right-handed cell') from exc
        if not np.isfinite([det,cond]).all() or det<=0 or cond>1e6:raise ValueError('unresolved right-handed cell')
    adj={k:[] for k in graph.nodes};dirs={}
    for eid,e in graph.edges.items():
        a,b=e.node_i,e.node_j
        if a==b or e.internal_points is not None and np.size(e.internal_points):
            raise ValueError('self loops and curved internal geometry not supported')
        # Construct each represented binary64 lifted chord with exact differences,
        # particularly for distant periodic representatives; angle remains numerical.
        try:
            p,q=graph.nodes[a].position,graph.nodes[b].position
            v=shifts.get(eid,(0,0,0))
            vector=np.array([float(Fraction(float(q[j]))-Fraction(float(p[j]))+
                         sum((Fraction(float(A[j,k]))*v[k] for k in range(3)),Fraction(0)))
                         for j in range(3)])
        except (TypeError,ValueError,OverflowError) as exc:raise ValueError('unrepresentable lifted chord') from exc
        scale=np.max(abs(vector))
        if not np.isfinite(scale) or scale<=0:raise ValueError('unresolved chord')
        direction=(vector/scale)/np.linalg.norm(vector/scale)
        adj[a].append(eid);adj[b].append(eid);dirs[a,eid]=direction;dirs[b,eid]=-direction
    if any(len(v)==0 or len(v)%2 or len(v)>8 for v in adj.values()):
        raise ValueError('all-even nonisolated degrees ≤8 required')
    # The exact combinatorial result is conditional on the angular classification.
    start=min(adj); seen={start};stack=[start]
    while stack:
        n=stack.pop()
        for eid in adj[n]:
            e=graph.edges[eid];v=e.node_j if e.node_i==n else e.node_i
            if v not in seen:seen.add(v);stack.append(v)
    if len(seen)!=len(adj):raise ValueError('connected quotient graph required')
    threshold=-math.cos(math.radians(max_turn_degrees)); margin=128*np.finfo(float).eps
    inventories=[[],[]]; uncertain=0
    for node,seq0 in sorted(adj.items()):
        seq=tuple(sorted(seq0));definite=set();possible=set()
        for i,a in enumerate(seq):
            for b in seq[i+1:]:
                dot=float(dirs[node,a]@dirs[node,b])
                if dot<=threshold-margin:definite.add((a,b))
                if dot<=threshold+margin:possible.add((a,b))
        uncertain+=len(possible-definite)
        for bag,allowed in zip(inventories,(definite,possible)):
            bag.append((node,tuple(matchings(seq,allowed))))
    def optimize(inventory):
        if any(not options for _,options in inventory):return dict(status='no_pairing_in_classified_set',states=0)
        total=math.prod(len(options) for _,options in inventory)
        best=None;chosen=None;tested=0
        for combo in product(*(options for _,options in inventory)):
            if tested>=max_states or (tested+1)*len(graph.edges)>max_edge_visits:
                return dict(status='unresolved_budget',states=tested,total=total,best_cycles=best,cycles=chosen)
            tested+=1
            cycles=follow(graph,[(node,local) for (node,_),local in zip(inventory,combo)],shifts)
            if require_zero_winding and any(c['winding']!=(0,0,0) for c in cycles):continue
            if best is None or len(cycles)<best:best=len(cycles);chosen=cycles
            if best==1:return dict(status='one_circuit_found',states=tested,total=total,best_cycles=best,cycles=chosen)
        return dict(status='complete_enumeration',states=tested,total=total,best_cycles=best,cycles=chosen)
    certain=optimize(inventories[0])
    maybe=certain if not uncertain else optimize(inventories[1])
    return dict(definite=certain,possible=maybe,uncertain_angle_pairs=uncertain)

def two_circles(n=16):
    # Two piecewise-linear planar loops, orthogonal tangents at their one
    # deliberately shared vertex; all other turns 360/n degrees.
    base=2**54+220
    nodes=[dict(id=base,position=[0.,0.,0.])];edges=[]
    for loop in range(2):
        keys=[base]
        for k in range(1,n):
            t=2*np.pi*k/n
            pos=(np.sin(t),1-np.cos(t),0.) if loop==0 else (0.,np.sin(t),1-np.cos(t))
            key=base+1+loop*(n-1)+(k-1);keys.append(key)
            nodes.append(dict(id=key,position=list(pos)))
        for k,(a,b) in enumerate(zip(keys,keys[1:]+keys[:1])):
            edges.append(dict(id=base+100+loop*n+k,node_i=a,node_j=b,radius=.01))
    return StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=edges))


if __name__ == "__main__":
    graph = two_circles()
    for angle in (30, 100, 102):
        classified = search(graph, max_turn_degrees=angle)
        result = classified["possible"]
        print(f"{angle}°: {result['status']}, {result.get('best_cycles')} circuit(s)")
