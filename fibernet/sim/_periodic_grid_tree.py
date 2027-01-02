"""Exact internal spanning-tree shortcut for verified complete parent-grid axes.

Coordinates identify an exact grid assignment and the integer image rows only.
Conductance, physical operator, numerical solver and diagnostics are unchanged.
Ineligible topology returns None; ordinary graph traversal remains the owner.
"""
import numpy as np

# Do not spend grid setup on small systems.
_MIN_NODES=4096
_STENCIL=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),
                   (1,0,1),(1,0,-1),(0,1,1),(0,1,-1)],dtype=np.int64)

def _grid_plan(positions, cell, endpoints, shifts, g, *, min_nodes=_MIN_NODES):
    N=len(positions);n=round(N**(1/3))
    if N<min_nodes or n<4 or n**3!=N or len(endpoints)<N or len(endpoints)>9*N:
        return None
    # Positions and cell have the same explicit input unit; scale for stability.
    P=np.asarray(positions,dtype=float);A=np.asarray(cell,dtype=float);s=np.asarray(shifts)
    if P.shape!=(N,3) or A.shape!=(3,3) or endpoints.shape!=(len(g),2) or s.shape!=(len(g),3):
        return None
    if not np.isfinite(P).all() or not np.isfinite(A).all() or not np.isfinite(g).all() or np.min(g)<=0:
        return None
    span=np.max(abs(A))
    if not np.isfinite(span) or span<=0:return None
    # Coordinate normalization is optional numerical eligibility only.
    # Even strict caller NumPy error settings must not turn an otherwise
    # valid graph (whose conductance is independent of coordinates) into
    # a failure when the reference geometry cannot be normalized.
    try:
        with np.errstate(over="ignore",under="ignore",invalid="ignore",divide="ignore"):
            normal_A=A/span;normal_P=P/span
            if not np.isfinite(normal_A).all() or not np.isfinite(normal_P).all():return None
            frac=np.linalg.solve(normal_A,normal_P.T).T*n
    except (np.linalg.LinAlgError,FloatingPointError):
        return None
    if not np.isfinite(frac).all() or np.max(abs(frac))>1e12:
        return None
    # A common subcell offset may arise from translating the full periodic cell.
    circular=np.mean(np.exp(2j*np.pi*frac),axis=0)
    if np.min(abs(circular))<.2:return None
    phase=np.angle(circular)/(2*np.pi)
    rounded=np.rint(frac-phase)
    if np.max(abs(frac-phase-rounded))>.4:return None
    ijk=rounded.astype(np.int64)
    order=np.ravel_multi_index((ijk%n).T,(n,n,n))
    if len(np.unique(order))!=N:return None
    # Individual packed shifts are int32; multiply into int64 before sum.
    v=ijk[endpoints[:,1]]-ijk[endpoints[:,0]]+np.multiply(s,n,dtype=np.int64)
    if np.any((v<-1)|(v>1)):return None
    table=np.full(27,-1,np.int64);reverse=np.zeros(27,bool)
    for k,d in enumerate(_STENCIL):
        for rev,o in ((False,d),(True,-d)):
            code=int((o[0]+1)*9+(o[1]+1)*3+o[2]+1)
            table[code]=k;reverse[code]=rev
    code=(v[:,0]+1)*9+(v[:,1]+1)*3+v[:,2]+1
    labels=table[code];flip=reverse[code]
    if np.any(labels<0):return None
    owner=np.where(flip,endpoints[:,1],endpoints[:,0])
    if len(np.unique(labels*N+owner))!=len(g):return None
    counts=np.bincount(labels,minlength=9);keep=counts>0
    if np.count_nonzero(keep)<3:return None
    return n,ijk,order,labels,flip,owner,counts,keep

def _regular_grid_tree_plan(positions,cell,endpoints,shifts,g,*,min_nodes=_MIN_NODES):
    """Exact spanning tree and image cycle rows for complete axis lines.
    Decline if even one reference axis edge is absent or direction ambiguous.
    All graph/shift/conductance admission belongs to the caller.
    """
    plan=_grid_plan(positions,cell,endpoints,shifts,g,min_nodes=min_nodes)
    if plan is None:return None
    n,ijk,order,labels,flip,owner,counts,keep=plan;N=len(order)
    if np.any(counts[:3]!=N):return None
    inv=np.argsort(order);child=np.arange(1,N)
    xyz=np.array(np.unravel_index(child,(n,n,n))).T
    axis=np.where(xyz[:,0]>0,0,np.where(xyz[:,1]>0,1,2))
    stride=np.array([n*n,n,1]);parent=child-stride[axis]
    assert np.all(parent<child)
    c=inv[child];p=inv[parent]
    lookup=np.full(9*N,-1,np.int64);lookup[labels*N+owner]=np.arange(len(endpoints))
    edge=lookup[axis*N+p]
    if np.any(edge<0):return None
    ij=endpoints[edge]
    forward=(ij[:,0]==p)&(ij[:,1]==c);back=(ij[:,1]==p)&(ij[:,0]==c)
    if not np.all(forward|back):return None
    sign=np.where(forward,1,-1)
    root=inv[0];raw_image=ijk//n;lift=raw_image[root]-raw_image
    D=np.asarray(shifts,dtype=np.int64)+lift[endpoints[:,0]]-lift[endpoints[:,1]]
    if np.any(D[edge]!=0) or np.max(abs(D))>2**53:return None
    # Parent-before-child ordering is directly proved by flattened index.
    tree=list(zip(map(int,c),map(int,p),map(int,edge),map(int,sign)))
    return D,tree,plan
