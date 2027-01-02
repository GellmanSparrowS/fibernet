"""Small disconnected winding components: exact integer gauge, bounded batched SVD.

No topology assumptions beyond each connected component containing at most
8 nodes and 64 active edges. Dense blocks are materialized only per chunk.
Every component independently enforces the existing dense rank, current and
energy balance gates. Original edge IDs and orientations are untouched.
"""
import numpy as np
from .linear_transport import _periodic_winding_rank
_MAX_WORK_ENTRIES=2_000_000

class _SmallPeriodicBatch:
    def __init__(self,rows,ends,D,n):
        self.rows=rows;self.ends=ends;self.D=D;self.n=n
        for x in (self.rows,self.ends,self.D):x.flags.writeable=False

    def evaluate(self,g,currents):
        n=self.n;m=self.rows.shape[1];out=[]
        chunk=max(1,_MAX_WORK_ENTRIES//(m*(n+3)))
        for lo in range(0,len(self.rows),chunk):
            rows=self.rows[lo:lo+chunk];ends=self.ends[lo:lo+chunk];D=self.D[lo:lo+chunk].astype(float)
            gg=g[rows];scale=gg.max(axis=1);normalized=gg/scale[:,None]
            if np.any(normalized.min(axis=1)<1e-12):raise ValueError('unresolved conducting contrast')
            N=len(rows);B=np.zeros((N,m,n-1));bi,ei=np.indices((N,m))
            for j,sign in ((0,-1.),(1,1.)):
                col=ends[:,:,j];keep=col!=n-1;B[bi[keep],ei[keep],col[keep]]=sign
            sg=np.sqrt(normalized);A=sg[:,:,None]*B;U=sg[:,:,None]*D
            try:u,s,vh=np.linalg.svd(A,full_matrices=False)
            except np.linalg.LinAlgError as exc:raise ValueError("unresolved dense component SVD") from exc
            if not np.isfinite(s).all() or np.any(s[:,-1]<=1e-10*s[:,0]):raise ValueError('unresolved dense component')
            phi=vh.transpose(0,2,1)@((u.transpose(0,2,1)@U)/s[:,:,None])
            Z=U-A@phi;I=sg[:,:,None]*Z
            C=Z.transpose(0,2,1)@Z
            def norm(x):return np.linalg.norm(x,axis=(1,2))
            if (not np.isfinite(C).all() or np.any(norm(D.transpose(0,2,1)@I-C)>2e-9*norm(C))
                    or np.any(norm(B.transpose(0,2,1)@I)>2e-9*norm(I))):
                raise ValueError('unresolved current/energy balance')
            currents[rows]=scale[:,None,None]*I
            out.append((np.sqrt(scale)[:,None,None]*Z).reshape(-1,3))
        return out

def batch_small_plans(ij,shifts,active,labels,lab,nc,ec,small):
    from ._periodic_connected_components import _bounded_lifts
    rows,nodes,lift,mask=_bounded_lifts(ij,shifts,labels,lab,nc,small)
    # Group component rows/nodes exactly once, independent of the supplied
    # conductances and current cell vectors.
    rows=rows[np.argsort(lab[rows],kind='stable')]
    nodes=nodes[np.argsort(labels[nodes],kind='stable')]
    eo=np.r_[0,np.cumsum(np.where(mask,ec,0),dtype=np.int64)]
    no=np.r_[0,np.cumsum(np.where(mask,nc,0),dtype=np.int64)]
    local=np.full(len(labels),-1,dtype=np.int8)
    local[nodes]=(np.arange(len(nodes))-np.repeat(no[small],nc[small])).astype(np.int8)
    plans=[];basis=[];types=np.unique(np.column_stack([nc[small],ec[small]]),axis=0)
    for n,m in types:
        n=int(n);m=int(m);components=small[(nc[small]==n)&(ec[small]==m)]
        e=rows[eo[components,None]+np.arange(m)]
        ends=local[ij[e]]
        if np.any(ends<0) or np.any(ends>=n):raise ValueError("invalid dense batch endpoints")
        D=shifts[e].astype(np.int64)+lift[ij[e,0]]-lift[ij[e,1]]
        # Index rows and endpoints consistently; large exact shifts are
        # representable after at most seven int32 increments.
        if np.max(abs(D))>2**53:raise ValueError('inexact winding magnitude')
        flat=D.reshape(-1,3)
        for lo in range(0,len(flat),262144):
            if len(basis)==3:break
            for w in np.unique(flat[lo:lo+262144],axis=0):
                v=tuple(map(int,w))
                if any(v) and _periodic_winding_rank(basis+[v])>len(basis):basis.append(v)
                if len(basis)==3:break
        plans.append(_SmallPeriodicBatch(active[e],ends,D,n))
    return plans,basis
