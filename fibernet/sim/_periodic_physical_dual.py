# SPDX-License-Identifier: MIT
"""Shared real/complex physical dual routing for periodic frame solvers.
Numerical equilibrium evidence, not rigorous floating-point certificates.
"""
from collections import deque
import numpy as np
from ._periodic_frame import _cross
from ._periodic_storage import _PackedPeriodicMembers,_PackedPeriodicEnds

def dual_routes(B,prepared,rows,shifts):
    n=len(rows)
    if isinstance(prepared,_PackedPeriodicMembers):
        ends=_PackedPeriodicEnds(prepared)
        def neighbors(i):
            for at in range(int(prepared.ptr[i]),int(prepared.ptr[i+1])):
                yield int(prepared.neighbors[at]),int(prepared.edge_indices[at]),int(prepared.signs[at])
    else:
        ends=[(rows[i],rows[j],key) for i,j,d,s,key in prepared];adj=[[] for _ in range(n)]
        for k,(i,j,key) in enumerate(ends):
            adj[i].append((j,k,1));adj[j].append((i,k,-1))
        def neighbors(i):return adj[i]
    lifts={0:(0,0,0)};todo=deque([0]);tree=[];tree_edges=set()
    while todo:
        i=todo.popleft()
        for j,k,sign in neighbors(i):
            if j in lifts:continue
            v=shifts.get(ends[k][2],(0,0,0))
            lifts[j]=tuple(a+sign*b for a,b in zip(lifts[i],v))
            tree.append((j,i,k));tree_edges.add(k);todo.append(j)
    if len(lifts)!=n:raise ValueError("iterative periodic dual requires one connected graph")
    basis=[];chords=[]
    for k,(i,j,key) in enumerate(ends):
        if k in tree_edges:continue
        v=shifts.get(key,(0,0,0));w=tuple(a+b-c for a,b,c in zip(v,lifts[i],lifts[j]))
        if any(w) and (not basis or any(_cross(basis[0],w))):
            basis.append(w);chords.append(k)
            if len(chords)==2:break
    if len(chords)!=2:raise ValueError("unresolved periodic dual winding chords")
    Bc=B.tocsr();tree_index=np.asarray(tree,dtype=np.int64).reshape(-1,3)
    inverse=np.empty((len(tree),6,6));parents=np.empty_like(inverse);axis=np.arange(6,dtype=np.int64)
    for start in range(0,len(tree),4096):
        stop=min(start+4096,len(tree));ch,pa,ek=tree_index[start:stop].T;r=6*ek[:,None,None]+axis[None,:,None]
        def block(nodes):
            c=6*nodes[:,None,None]+axis[None,None,:];rr,cc=np.broadcast_arrays(r,c)
            return np.asarray(Bc[rr.ravel(),cc.ravel()]).reshape(-1,6,6)
        Tc=block(ch).transpose(0,2,1);Tp=block(pa).transpose(0,2,1);inv=np.linalg.inv(Tc)
        if not np.isfinite(inv).all() or np.any(np.linalg.norm(Tc@inv-np.eye(6),axis=(1,2))>1e-8):
            raise ValueError("unresolved periodic dual local end load")
        inverse[start:stop]=inv;parents[start:stop]=Tp
    def route(g,save=False):
        pending=g.reshape(n,6,-1).copy()
        correction=np.zeros((B.shape[0],pending.shape[-1]),dtype=pending.dtype) if save else None
        for index in range(len(tree)-1,-1,-1):
            child,parent,k=tree[index];xx=inverse[index]@pending[child]
            pending[parent]-=parents[index]@xx;pending[child]=0.
            if save:correction[6*k:6*k+6]=xx
        return pending[0],correction
    # Only two six-row member blocks are nonzero. Keep their exact
    # coefficient maps; avoid a huge dense six-column all-zero array.
    chord_blocks=[];target=np.vstack((np.eye(3),np.zeros((3,3))))
    for k in chords:
        j=ends[k][1];Tj=Bc[6*k:6*k+6,6*j:6*j+6].toarray()
        chord_blocks.append(np.linalg.solve(Tj.T,target))
    chord_rhs=np.zeros((B.shape[1],6))
    for ix,k in enumerate(chords):
        chord_rhs[:,3*ix:3*ix+3]=Bc[6*k:6*k+6,:].T@chord_blocks[ix]
    root_chord,_=route(chord_rhs)
    def correction(P,check=True):
        root,_=route(B.T@P)
        coef,_,rank,singular=np.linalg.lstsq(root_chord[3:],root[3:],rcond=None)
        if rank!=3 or not np.isfinite(singular).all() or singular[-1]<=1e-8*singular[0]:
            raise ValueError("unresolved periodic dual root torque routes")
        dc=np.zeros_like(P)
        for ix,k in enumerate(chords):
            dc[6*k:6*k+6]=chord_blocks[ix]@coef[3*ix:3*ix+3]
        _,dt=route(B.T@(P-dc),True)
        d=dc+dt;Y=P-d
        # Including the eliminated datum and all Cartesian force/moment DOFs.
        if not check:return d,Y,None
        im=B.T@Y;norm=np.linalg.norm(Y,axis=0);f=np.arange(B.shape[1])%6<3
        eq=[]
        for mask in (f,~f):
            den=np.linalg.norm(B[:,mask].data)*norm
            eq.append(float(np.max(np.linalg.norm(im[mask],axis=0)/den)))
        if not np.isfinite(eq).all() or max(eq)>1e-8:raise ValueError("dual force/moment not resolved")
        return d,Y,eq
    return correction

