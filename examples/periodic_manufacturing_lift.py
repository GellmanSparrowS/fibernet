"""Lift existing quotient-graph manufacturing trails without editing topology.

This is a source-only path diagnostic, not toolpath qualification or G-code.
GraphBatch provenance uses signed int64 IDs (including IDs above 2**53).
The input must be a connected, nonempty 3D graph. Returned positions are
in the caller-declared m or mm; no physical unit
conversion is performed by the lift. Open trails have a chart-dependent
net integer lift and parity; only closed quotient loops have gauge-invariant
winding. Graph closure and zero winding are not evidence of manufacturability.
"""
from collections.abc import Mapping
from numbers import Integral,Real
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.gen.manufacturing_trails import manufacturing_trails_from_graph


def route_lifts(graph, cell, image_shift, *, length_unit):
    """Return exact integer net lifts and displayed unwrapped route coordinates."""
    if type(graph) is not StructureGraph or graph.dimension!=3:
        raise TypeError('expected ordinary 3D StructureGraph')
    if not (1<=len(graph.nodes)<=4096 and 1<=len(graph.edges)<=4096):
        raise ValueError('bounded periodic trail diagnostic')
    if not isinstance(length_unit,str) or length_unit not in ('m','mm'):
        raise ValueError('explicit m or mm required')
    if np.ma.isMaskedArray(cell):
        raise ValueError('masked cell')
    if isinstance(cell,(tuple,list)):
        if len(cell)!=3 or any(not isinstance(row,(tuple,list,np.ndarray)) or np.ma.isMaskedArray(row) or np.shape(row)!=(3,) for row in cell):
            raise ValueError('expected 3x3 cell')
        if any(np.ma.isMaskedArray(x) for row in cell for x in row):
            raise ValueError('masked cell')
    raw=np.asarray(cell,dtype=object)
    if raw.shape!=(3,3) or any(not isinstance(x,Real) or isinstance(x,(bool,np.bool_)) or np.ma.isMaskedArray(x) for x in raw.flat):
        raise ValueError('expected real right-handed 3x3 cell')
    try:A=np.asarray(raw,float)
    except (OverflowError,ValueError,TypeError) as exc:raise ValueError('unrepresentable cell') from exc
    if not np.isfinite(A).all() or not np.any(A):
        raise ValueError('unresolved right-handed cell')
    with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
        normalized=A/np.max(np.abs(A))
        try:det=np.linalg.det(normalized);cond=np.linalg.cond(normalized)
        except np.linalg.LinAlgError as exc:raise ValueError('unresolved right-handed cell') from exc
    if not np.isfinite([det,cond]).all() or det<=0 or cond>1e6:
        raise ValueError('unresolved right-handed cell')
    if not isinstance(image_shift,Mapping):raise TypeError('image shifts must map stable edge IDs')
    shifts={}
    for key,v in image_shift.items():
        if not isinstance(key,Integral) or isinstance(key,(bool,np.bool_)) or int(key) not in graph.edges:
            raise ValueError('unknown stable edge ID')
        if np.ma.isMaskedArray(v):raise ValueError('masked image shift')
        try:s=tuple(v)
        except TypeError as exc:raise ValueError('expected integer triple') from exc
        if len(s)!=3 or any(not isinstance(x,Integral) or isinstance(x,(bool,np.bool_)) or abs(int(x))>16 for x in s):
            raise ValueError('expected bounded signed integer triple')
        shifts[int(key)]=tuple(map(int,s))
    for key,e in graph.edges.items():
        if e.node_i==e.node_j:
            raise ValueError('undirected route rows do not resolve periodic self-loop orientation')
        if e.internal_points is not None and np.size(e.internal_points):
            raise ValueError('simple straight reference diagnostic only')
    trails,snapshot=manufacturing_trails_from_graph(graph,graph_id='synthetic-periodic',length_unit=length_unit,coordinate_frame='periodic reference')
    xy=np.asarray(snapshot.positions,float)
    # Actual snapshot combines source stable IDs with dense rows. Verify exact mapping.
    results=[]
    for stroke in range(trails.stroke_count):
        ns=trails.route_nodes[trails.stroke_node_ptr[stroke]:trails.stroke_node_ptr[stroke+1]]
        es=trails.route_edges[trails.stroke_edge_ptr[stroke]:trails.stroke_edge_ptr[stroke+1]]
        w=[0,0,0];image=[tuple(w)];ids=[]
        for i,row in enumerate(es):
            eid=int(snapshot.edge_ids[row]);e=graph.edges[eid]
            a,b=int(snapshot.node_ids[ns[i]]),int(snapshot.node_ids[ns[i+1]])
            if (a,b)==(e.node_i,e.node_j):sig=1
            elif (a,b)==(e.node_j,e.node_i):sig=-1
            else:raise ArithmeticError('snapshot edge identity mismatch')
            shift=shifts.get(eid,(0,0,0))
            w=[u+sig*v for u,v in zip(w,shift)];image.append(tuple(w));ids.append(eid)
        positions=xy[ns]+np.asarray(image,float)@A.T
        if not np.isfinite(positions).all():raise ValueError('unrepresentable lifts')
        chord=positions[1:]-positions[:-1]
        # Validate with direct source formulas; numeric coordinates only for visualization.
        pairs=np.array([np.asarray(graph.nodes[int(snapshot.node_ids[j])].position)-np.asarray(graph.nodes[int(snapshot.node_ids[i])].position) for i,j in zip(ns[:-1],ns[1:])])
        expected=pairs+np.diff(np.array(image,dtype=int),axis=0)@A.T
        sizes=np.linalg.norm(expected,axis=1)
        if np.any(~np.isfinite(sizes)) or np.any(sizes<=0):raise ValueError('zero/unresolved lifted chord')
        if np.any(np.linalg.norm(chord-expected,axis=1)>1e-9*sizes):raise ValueError('unresolved lifted coordinates')
        closed=bool(trails.closed[stroke]);net=tuple(w)
        results.append(dict(quotient_closed=closed,net_integer_lift=net,
            closed_zero_winding=closed and net==(0,0,0),unwrapped_positions=positions,
            stable_edge_ids=tuple(ids),stable_node_ids=tuple(map(int,snapshot.node_ids[ns]))))
    # The parity of an edge-once route's total lift is orientation invariant,
    # regardless of Euler traversal choices. For the connected all-even
    # case (one closed stroke), an odd coordinate obstructs zero winding.
    parity=tuple(sum(shifts.get(eid,(0,0,0))[k] for eid in graph.edges)%2 for k in range(3))
    return results,parity

def fixture(case='odd',rebase=False,reverse=False):
    # Two triangles sharing their first vertex when case is parity_even_no_zero.
    B=2**54+80;A=np.diag([1.,1.2,.8])
    coords=np.array([[.1,.1,.1],[.4,.2,.2],[.7,.1,.2],[.3,.7,.3],[.6,.75,.45]])
    edges=[(0,1),(1,2),(2,0)]
    ss=[(0,0,0),(0,0,0),(1,0,0)]
    if case=='zero':ss=[(1,0,0),(-1,0,0),(0,0,0)]
    if case=='parity_even_no_zero':
        edges+= [(0,3),(3,4),(4,0)]
        ss=[(0,0,0),(0,0,0),(2,0,0),(0,0,0),(0,0,0),(4,0,0)]
    else:coords=coords[:3]
    k=np.array([[1,-1,0],[-1,0,2],[0,2,1],[1,0,-2],[-1,1,0]])[:len(coords)] if rebase else np.zeros((len(coords),3),int)
    nodes=[dict(id=B+i,position=(p+A@k[i]).tolist()) for i,p in enumerate(coords)]
    ed=[];sh={}
    for i,((u,v),s) in enumerate(zip(edges,ss)):
        if reverse:u,v=v,u;s=tuple(-x for x in s)
        eid=B+100+i;sh[eid]=tuple(np.asarray(s)+k[u]-k[v])
        ed.append(dict(id=eid,node_i=B+u,node_j=B+v,radius=.01))
    return StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=ed)),A,sh


if __name__=='__main__':
    import json
    for case in ('odd','zero','parity_even_no_zero'):
        g,A,s=fixture(case)
        r,parity=route_lifts(g,A,s,length_unit='mm')
        print(json.dumps(dict(case=case,quotient_closed=r[0]['quotient_closed'],
            integer_winding=r[0]['net_integer_lift'],winding_parity=parity,
            closed_zero_winding=r[0]['closed_zero_winding'])))
