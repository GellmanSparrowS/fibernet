# SPDX-License-Identifier: MIT
"""Bounded optional full-rank periodic beam AMG with independent dual checks."""
from collections import deque
from inspect import signature
import numpy as np
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import cg

_MAX_NODES=120000
_MAX_EDGES=1000000
_MAX_ITERATIONS=500
_MAX_COMPLEXITY=5.
_MAX_HIERARCHY_ENTRIES=20_000_000

def _hierarchy_entry_limit(nodes,edges,packed):
    if not packed:return _MAX_HIERARCHY_ENTRIES
    if nodes>86000 or edges>520000:return 155_000_000
    return 80_000_000 if nodes>48000 or edges>282000 else 44_000_000

_MIN_RELATIVE_MODE=1e-5
_DUAL_TOLERANCE=2e-9

def require_amg():
    try:
        import pyamg
    except ImportError as exc:
        raise ImportError("periodic frame solver='amg-cg' requires FiberNet[solid-iterative]") from exc
    return pyamg


def _directional_equilibrium(B, response, directions):
    f=(np.arange(B.shape[1])%6)<3
    r=response@directions
    im=B.T@r
    norms=np.linalg.norm(r,axis=0)
    out=[]
    for mask in (f,~f):
        den=np.linalg.norm(B[:,mask].data)*norms
        if not np.isfinite(den).all() or np.any(den<=0):
            raise ValueError("unresolved iterative periodic direction")
        out.append(float(np.max(np.linalg.norm(im[mask],axis=0)/den)))
    return out


def _dual_response(B,G,R,prepared,rows,shifts,volume,directions,C):
    """Route the primal residual through physical member-end loads.

    Two independent winding chords resolve the root torque left by a tree.
    The resulting discrete dual is tested in floating point on every node
    (including the fixed translation datum). It is not a rigorous bound.
    """
    from ._periodic_storage import _PackedPeriodicMembers
    if isinstance(prepared,_PackedPeriodicMembers):
        from ._periodic_physical_dual import dual_routes
        d,Y,_=dual_routes(B,prepared,rows,shifts)(R,check=False)
    else:
        from ._periodic_frame import _cross
        ends=[(rows[i],rows[j],key) for i,j,d,s,key in prepared]
        n=len(rows);adj=[[] for _ in range(n)]
        for k,(i,j,key) in enumerate(ends):
            adj[i].append((j,k,1));adj[j].append((i,k,-1))
        lifts={0:(0,0,0)};todo=deque([0]);tree=[];tree_edges=set()
        while todo:
            i=todo.popleft()
            for j,k,sign in adj[i]:
                if j in lifts:continue
                v=shifts.get(ends[k][2],(0,0,0))
                lifts[j]=tuple(a+sign*b for a,b in zip(lifts[i],v))
                tree.append((j,i,k));tree_edges.add(k);todo.append(j)
        if len(lifts)!=n:
            raise ValueError("iterative periodic dual requires one connected graph")
        basis=[];chords=[]
        for k,(i,j,key) in enumerate(ends):
            if k in tree_edges:continue
            v=shifts.get(key,(0,0,0))
            w=tuple(a+b-c for a,b,c in zip(v,lifts[i],lifts[j]))
            if any(w) and (not basis or any(_cross(basis[0],w))):
                basis.append(w);chords.append(k)
                if len(chords)==2:break
        if len(chords)!=2:
            raise ValueError("unresolved periodic dual winding chords")
        Bc=B.tocsr()
        matrices=[]
        for child,parent,k in tree:
            Tc=Bc[6*k:6*k+6,6*child:6*child+6].toarray()
            Tp=Bc[6*k:6*k+6,6*parent:6*parent+6].toarray()
            inverse=np.linalg.inv(Tc.T)
            if not np.isfinite(inverse).all() or np.linalg.norm(Tc.T@inverse-np.eye(6))>1e-8:
                raise ValueError("unresolved periodic dual local end load")
            matrices.append((child,parent,k,inverse,Tp.T))
    
        def route(g,save=False):
            pending=g.reshape(n,6,-1).copy()
            correction=np.zeros((B.shape[0],pending.shape[-1])) if save else None
            for child,parent,k,inv,Tp in reversed(matrices):
                x=inv@pending[child]
                pending[parent]-=Tp@x
                pending[child]=0.
                if save:correction[6*k:6*k+6]=x
            return pending[0],correction
    
        chord=np.zeros((B.shape[0],6))
        target=np.vstack((np.eye(3),np.zeros((3,3))))
        for ix,k in enumerate(chords):
            j=ends[k][1]
            Tj=Bc[6*k:6*k+6,6*j:6*j+6].toarray()
            chord[6*k:6*k+6,3*ix:3*ix+3]=np.linalg.solve(Tj.T,target)
        root,_=route(B.T@R)
        root_chord,_=route(B.T@chord)
        coef,_,rank,singular=np.linalg.lstsq(root_chord[3:],root[3:],rcond=None)
        if rank!=3 or not np.isfinite(singular).all() or singular[-1]<=1e-8*singular[0]:
            raise ValueError("unresolved periodic dual root torque routes")
        dc=chord@coef
        _,dt=route(B.T@(R-dc),True)
        d=dc+dt;Y=R-d
    gap=d.T@d/volume
    lower=(G.T@Y+Y.T@G-Y.T@Y)/volume
    ef,em=_directional_equilibrium(B,Y,directions)
    relative_gap=float(np.linalg.norm(directions.T@gap@directions))
    identity=float(np.linalg.norm(directions.T@(C-lower-gap)@directions))
    relative_lower=directions.T@lower@directions
    eig=np.linalg.eigvalsh(.5*(relative_lower+relative_lower.T))
    if (not np.isfinite([ef,em,relative_gap,identity]).all() or
            not np.isfinite(eig).all() or max(ef,em,relative_gap,identity)>_DUAL_TOLERANCE or
            eig[0]<1-_DUAL_TOLERANCE or eig[-1]>1+_DUAL_TOLERANCE):
        raise ValueError("unresolved iterative periodic dual directional energy")
    return ef,em,relative_gap,identity


def solve_amg(B,G,keep,volume,affine_sum,prepared,ids,rows,shifts,h,beam_model):
    """Use the exact linear owner compatibility matrix; no independent FEM assembly."""
    from ._periodic_frame import PeriodicFrameIterativeHomogenization,_readonly,_ORDER
    pyamg=require_amg()
    norm=np.sqrt(np.asarray(B.power(2).sum(axis=0)).ravel())
    if not np.isfinite(norm).all() or np.any(norm<=0) or not np.isfinite(G).all():
        raise ValueError("unresolved iterative periodic compatibility")
    free=np.zeros(B.shape[1],bool);free[keep]=True
    A=(B@diags(1/norm)).tocsr()
    # Pad the original fixed translations with unit rows for six-DOF blocks.
    from ._periodic_storage import _PackedPeriodicMembers
    packed=isinstance(prepared,_PackedPeriodicMembers)
    if packed:
        # Exactly the same pinned normal equations, avoiding two large
        # sparse projection products and keeping one block-CSR matrix.
        K=(A.T@A).tocsr();fixed=np.flatnonzero(~free)
        for j in fixed:K.data[K.indptr[j]:K.indptr[j+1]]=0.
        for lo in range(0,K.nnz,1_000_000):
            hi=min(K.nnz,lo+1_000_000);K.data[lo:hi]*=free[K.indices[lo:hi]]
        K.setdiag(np.where(free,K.diagonal(),1.));K.eliminate_zeros();K.sort_indices()
    else:
        W=diags(free.astype(float))
        K=(W@(A.T@A)@W+diags((~free).astype(float))).tocsr()
    if not np.isfinite(K.data).all() or np.any(K.diagonal()<=0):
        raise ValueError("unresolved iterative periodic normal matrix")
    rhs=-(A.T@G);rhs[~free]=0.
    modes=np.tile(np.eye(6),(len(ids),1))*norm[:,None]
    # Six coordinate modes are near-null candidates, not exact periodic
    # rigid rotations. Include all six for slender-section robustness.
    modes[~free]=0.
    if packed:K=K.tobsr(blocksize=(6,6))
    pre=pyamg.smoothed_aggregation_solver(K if packed else K.tobsr(blocksize=(6,6)),B=modes,
        symmetry="symmetric",max_coarse=80,max_levels=8,
        presmoother=("block_gauss_seidel",{"sweep":"symmetric"}),
        postsmoother=("block_gauss_seidel",{"sweep":"symmetric"}))
    entries=sum(level.A.nnz+getattr(level,"P",csr_matrix((0,0))).nnz+
                getattr(level,"R",csr_matrix((0,0))).nnz for level in pre.levels)
    if not 1<=pre.operator_complexity()<=_MAX_COMPLEXITY or entries>_hierarchy_entry_limit(len(ids),len(prepared),packed):
        raise ValueError("iterative periodic preconditioner exceeds resource limit")
    M=pre.aspreconditioner();sol=[];iterations=[]
    if packed:del modes
    keyword="rtol" if "rtol" in signature(cg).parameters else "tol"
    for b in rhs.T:
        counter=[0]
        # Normalize explicitly so small finite loads are not mistaken for zero.
        scale=float(np.max(abs(b),initial=0.))
        if not np.isfinite(scale):raise ValueError("unresolved iterative periodic right hand side")
        if scale==0:
            x=np.zeros_like(b)
        else:
            normalized=b/scale
            if np.any((b!=0.)&(normalized==0.)):
                raise ValueError("iterative periodic scaling loses a load")
            z,status=cg(K,normalized,M=M,atol=0.,maxiter=_MAX_ITERATIONS,
                callback=lambda _:counter.__setitem__(0,counter[0]+1),**{keyword:1e-11})
            x=z*scale
            if (status or not np.isfinite(x).all() or np.any((z!=0.)&(x==0.)) or
                    np.linalg.norm(K@z-normalized)>1e-9*np.linalg.norm(normalized)):
                raise ValueError("unresolved iterative periodic CG")
            if packed:
                # Independent original compatibility normal equation check,
                # not merely the AMG provider's normal matrix.
                pinned=z.copy();pinned[~free]=0.
                checked=A.T@(A@pinned);checked[~free]=z[~free]
                if (not np.isfinite(checked).all() or
                        np.linalg.norm(checked-normalized)>1e-9*np.linalg.norm(normalized)):
                    raise ValueError("unresolved iterative periodic original normal equations")
        sol.append(x);iterations.append(counter[0])
    x=np.asarray(sol).T
    if np.any(x[~free]):
        raise ValueError("unresolved iterative periodic gauge")
    R=G+A@x
    if packed:del pre,M,K,A,rhs,sol,free,b
    C=R.T@R/volume;S=G.T@R/volume;Aff=affine_sum/volume
    if not all(np.isfinite(v).all() for v in (C,S,Aff)):
        raise ValueError("nonfinite iterative periodic energy")
    ev,V=np.linalg.eigh(C)
    # Full rank was established exactly by the original winding owner.
    # The bounded relative-energy admission is intentionally stronger than
    # accepting every mathematically positive computed eigenvalue.
    affine_norm=np.linalg.norm(Aff)
    if not np.isfinite(affine_norm) or affine_norm<=0 or ev[0]<_MIN_RELATIVE_MODE*affine_norm:
        raise ValueError("unresolved iterative periodic weak direction")
    directions=V/np.sqrt(ev)
    ef,em=_directional_equilibrium(B,R,np.column_stack((np.eye(6),directions)))
    hm=max(float(np.linalg.norm(C-S)/affine_norm),float(np.max(abs(directions.T@(C-S)@directions))))
    if not np.isfinite([ef,em,hm]).all() or max(ef,em,hm)>1e-8:
        raise ValueError("unresolved iterative periodic equilibrium or energy")
    # Check the affine bound before the dual pass.
    if np.min(np.linalg.eigvalsh(.5*(Aff-C+(Aff-C).T)))<-1e-9*affine_norm:
        raise ValueError("unresolved iterative periodic affine energy bound")
    try:
        df,dm,gap,identity=_dual_response(B,G,R,prepared,rows,shifts,volume,directions,C)
    except np.linalg.LinAlgError as exc:
        raise ValueError("unresolved iterative periodic dual routing") from exc
    fluctuation=(x/norm[:,None]).reshape(len(ids),6,6)
    translation=fluctuation[:,:3,:];rotation=fluctuation[:,3:,:]/h
    if not np.isfinite(translation).all() or not np.isfinite(rotation).all():
        raise ValueError("unresolved iterative periodic fluctuations")
    return PeriodicFrameIterativeHomogenization(
        _readonly(C),_readonly(Aff),_readonly(S),_ORDER,"Pa",volume,
        ef,em,hm,None,None,None,0,beam_model,6,tuple(ids),
        _readonly(translation),_readonly(rotation),iterations=tuple(iterations),
        dual_equilibrium_force_relative=df,dual_equilibrium_moment_relative=dm,
        dual_energy_gap_relative=gap,dual_energy_identity_relative=identity)
