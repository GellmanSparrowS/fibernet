"""Exact integer-lift spanning tree for a large connected packed component.

Sparse graph discovery chooses a real edge for every parent-child relation;
parallel edges retain their full physical row inventory. No geometric
coordinates, conductance averages, or implicit periodic pairing enter D.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,breadth_first_order

def _connected_tree_arrays(ij,shifts,N):
    if (type(ij) is not np.ndarray or type(shifts) is not np.ndarray or
            ij.ndim!=2 or ij.shape[1]!=2 or shifts.shape!=(len(ij),3) or
            ij.dtype.kind not in 'iu' or shifts.dtype.kind not in 'iu' or not 1<=N<=1000000):
        raise ValueError("invalid packed topology")
    if not len(ij) or np.min(ij)<0 or np.max(ij)>=N or np.any(ij[:,0]==ij[:,1]):
        return None
    # Key within N^2, bounded by caller N<=1,000,000.
    a=np.minimum(ij[:,0],ij[:,1]).astype(np.int64)
    b=np.maximum(ij[:,0],ij[:,1]).astype(np.int64)
    keys=a*N+b;unique,first=np.unique(keys,return_index=True)
    # Release original edge-length key workspaces before sparse discovery.
    del a,b,keys
    aa=unique//N;bb=unique%N
    # Only topology for discovery; no averaging actual physical edge weights.
    graph=coo_matrix((np.ones(2*len(unique),dtype=bool),
                     (np.r_[aa,bb],np.r_[bb,aa])),shape=(N,N)).tocsr()
    del aa,bb
    if connected_components(graph,directed=False,return_labels=False)!=1:
        return None
    order,pred=breadth_first_order(graph,0,directed=False,return_predecessors=True)
    del graph
    if len(order)!=N or order[0]!=0:return None
    c=order[1:].astype(np.int64);p=pred[c].astype(np.int64)
    if np.any(p<0):return None
    visit=np.empty(N,dtype=np.int64);visit[order]=np.arange(N)
    if np.any(visit[p]>=visit[c]):return None
    pair=np.minimum(c,p)*N+np.maximum(c,p);loc=np.searchsorted(unique,pair)
    if np.any(loc>=len(unique)) or not np.array_equal(unique[loc],pair):return None
    edge=first[loc];del first,unique,pair,loc
    ends=ij[edge]
    forward=(ends[:,0]==p)&(ends[:,1]==c);back=(ends[:,0]==c)&(ends[:,1]==p)
    if not np.all(forward|back):return None
    sign=np.where(forward,1,-1);del ends,forward,back,visit
    lift=np.zeros((N,3),np.int64)
    for child,parent,e,d in zip(c,p,edge,sign):lift[child]=lift[parent]+d*shifts[e]
    D=shifts+lift[ij[:,0]]-lift[ij[:,1]]
    if np.any(D[edge]!=0) or np.max(abs(D))>2**53:return None
    return D,c,p,edge,sign

def connected_tree(ij,shifts,N):
    plan=_connected_tree_arrays(ij,shifts,N)
    if plan is None:return None
    D,c,p,edge,sign=plan
    tree=list(zip(map(int,c),map(int,p),map(int,edge),map(int,sign)))
    return D,tree

def connected_winding(ij,shifts,N):
    """Exact zero/nonzero cycle winding, without materializing Python tree tuples."""
    plan=_connected_tree_arrays(ij,shifts,N)
    return None if plan is None else bool(np.any(plan[0]))
