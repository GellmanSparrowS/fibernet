"""Exact integer-gauge filter for disconnected periodic components.

A component is nonwinding iff its oriented edge shifts are a vertex-potential
coboundary. On components of at most 64 vertices, a multisource breadth-first
lift is bounded to 63 expansions. Larger components use the exact sparse
spanning-tree lift, grouped once by original component ID. Only zero-winding
components are removed; small winding components are batched while larger
ones retain the solve guard.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ._periodic_connected_tree import connected_tree,connected_winding
from ._periodic_packed_incidence import _PackedIncidence
from .linear_transport import _periodic_winding_rank
_MAX_HIGH_CYCLIC_COMPONENTS=64
_MAX_SMALL=64;_CHUNK=262144

def _bounded_lifts(ij,shifts,labels,lab,nc,small):
    """Shared exact integer BFS gauge for explicitly bounded components."""
    N=len(labels);M=len(ij);count=len(nc)
    if not len(small) or np.max(nc[small])>_MAX_SMALL:raise ValueError("bounded component lift domain")
    # Inputs have already passed int64 bounded node/shift validation upstream.
    # Each lift has at most 63 additions of signed int32 shifts. Never use
    # floating positions, weighting, or approximate thresholds here.
    is_small=np.zeros(count,dtype=bool);is_small[small]=True
    rows=np.flatnonzero(is_small[lab]);nodes=np.flatnonzero(is_small[labels])
    root=np.full(count,N,dtype=np.int32);np.minimum.at(root,labels[nodes],nodes.astype(np.int32))
    seen=np.zeros(N,dtype=bool);seen[root[small]]=True;lift=np.zeros((N,3),dtype=np.int64)
    for _ in range(int(np.max(nc[small]))-1):
        if np.all(seen[nodes]):break
        chosen=np.full(N,M,dtype=np.int64)
        for lo in range(0,len(rows),_CHUNK):
            edge=rows[lo:lo+_CHUNK];a,b=ij[edge].T;sa=seen[a];sb=seen[b]
            forward=sa&~sb;backward=sb&~sa
            np.minimum.at(chosen,b[forward],edge[forward]);np.minimum.at(chosen,a[backward],edge[backward])
        children=np.flatnonzero(chosen!=M)
        if not len(children):raise ValueError('unresolved bounded component lift')
        edge=chosen[children];a,b=ij[edge].T;forward=b==children;parent=np.where(forward,a,b)
        if not np.all(seen[parent]) or np.any(seen[children]) or not np.all(forward|(a==children)):
            raise ValueError('invalid integer gauge forest')
        sign=np.where(forward,1,-1).astype(np.int64)
        lift[children]=lift[parent]+sign[:,None]*shifts[edge].astype(np.int64)
        seen[children]=True
    if not np.all(seen[nodes]):raise ValueError('incomplete bounded component lift')
    return rows,nodes,lift,is_small

def potentially_winding(ij,shifts,labels,lab,nc,cyclic):
    """Retain unclassified large components and all small ones with nonzero cycle lift."""
    small=cyclic[nc[cyclic]<=_MAX_SMALL]
    if not len(small):return cyclic
    rows,nodes,lift,is_small=_bounded_lifts(ij,shifts,labels,lab,nc,small)
    count=len(nc)
    wind=np.zeros(count,dtype=bool)
    for lo in range(0,len(rows),_CHUNK):
        edge=rows[lo:lo+_CHUNK];a,b=ij[edge].T
        mismatch=np.any(shifts[edge].astype(np.int64)+lift[a]-lift[b]!=0,axis=1)
        wind[lab[edge[mismatch]]]=True
    return cyclic[~is_small[cyclic]|wind[cyclic]]

def _large_winding(ij,shifts,labels,lab,nc,cyclic):
    """Classify remaining large candidates once, with O(N+M) grouped storage."""
    large=cyclic[nc[cyclic]>_MAX_SMALL]
    if not len(large):return cyclic
    mask=np.zeros(len(nc),bool);mask[large]=True
    rows=np.flatnonzero(mask[lab]);nodes=np.flatnonzero(mask[labels])
    rows=rows[np.argsort(lab[rows],kind='stable')]
    nodes=nodes[np.argsort(labels[nodes],kind='stable')]
    # Group counts use the full label domain, including isolated nodes and
    # small components which have already been classified.
    ec=np.bincount(lab[rows],minlength=len(nc))
    eo=np.r_[0,np.cumsum(ec,dtype=np.int64)]
    no=np.r_[0,np.cumsum(np.where(mask,nc,0),dtype=np.int64)]
    local=np.full(len(labels),-1,dtype=np.int32);keep=np.ones(len(nc),bool)
    for k in large:
        vv=nodes[no[k]:no[k+1]];ee=rows[eo[k]:eo[k+1]]
        local[vv]=np.arange(len(vv),dtype=np.int32)
        winding=connected_winding(local[ij[ee]],shifts[ee],len(vv))
        if winding is None:raise ValueError('unresolved large component lift')
        keep[k]=winding
    return cyclic[keep[cyclic]]

def component_plans(ij,shifts,active,N):
    graph=coo_matrix((np.ones(len(ij),dtype=bool),(ij[:,0],ij[:,1])),shape=(N,N)).tocsr()
    count,labels=connected_components(graph,directed=False,return_labels=True);del graph
    if count<=1:raise ValueError('unresolved large connected periodic component')
    lab=labels[ij[:,0]]
    if not np.array_equal(lab,labels[ij[:,1]]):raise ValueError('invalid positive component partition')
    nc=np.bincount(labels,minlength=count);ec=np.bincount(lab,minlength=count)
    shifted=np.zeros(count,dtype=bool);shifted[lab[np.any(shifts!=0,axis=1)]]=True
    cyclic=np.flatnonzero((ec>=nc)&shifted)
    if len(cyclic)>_MAX_HIGH_CYCLIC_COMPONENTS:cyclic=potentially_winding(ij,shifts,labels,lab,nc,cyclic)
    if len(cyclic)>_MAX_HIGH_CYCLIC_COMPONENTS:cyclic=_large_winding(ij,shifts,labels,lab,nc,cyclic)
    components=[];winding=[]
    if len(cyclic)>_MAX_HIGH_CYCLIC_COMPONENTS:
        from ._periodic_small_component_batch import batch_small_plans
        # Small components use a bounded dense batched owner; the guard for
        # larger components is unchanged. All positive components and original
        # rows remain exact; no pruning of genuine conducting loops.
        small=cyclic[(nc[cyclic]<=8)&(ec[cyclic]<=64)]
        rest=cyclic[(nc[cyclic]>8)|(ec[cyclic]>64)]
        if len(rest)>_MAX_HIGH_CYCLIC_COMPONENTS:
            raise ValueError('packed topology above generic bound has too many cyclic positive components with potential winding')
        if len(small):
            parts,wind=batch_small_plans(ij,shifts,active,labels,lab,nc,ec,small)
            components.extend(parts);winding.extend(wind)
        cyclic=rest
    if not len(cyclic):return tuple(components),_periodic_winding_rank(winding)
    if len(cyclic)>1:
        order=np.argsort(lab,kind='stable');offset=np.r_[0,np.cumsum(ec,dtype=np.int64)]
        node_order=np.argsort(labels,kind='stable');node_offset=np.r_[0,np.cumsum(nc,dtype=np.int64)]
    local=np.full(N,-1,dtype=np.int32)
    for k in cyclic:
        if len(cyclic)==1:nodes=np.flatnonzero(labels==k);rows=np.flatnonzero(lab==k)
        else:nodes=node_order[node_offset[k]:node_offset[k+1]];rows=order[offset[k]:offset[k+1]]
        size=len(nodes);local[nodes]=np.arange(size,dtype=np.int32);ends=local[ij[rows]]
        plan=connected_tree(ends,shifts[rows],size)
        if plan is None:raise ValueError('unresolved packed cyclic component')
        D,tree=plan;unique=np.unique(D[np.any(D!=0,axis=1)],axis=0);wind=[tuple(map(int,v)) for v in unique];rank=_periodic_winding_rank(wind)
        if rank:winding.extend(wind);components.append((active[rows],_PackedIncidence(ends,size),D.astype(float),tree,rank))
    return tuple(components),_periodic_winding_rank(winding)
