# SPDX-License-Identifier: MIT
"""Scaled Steihaug trust-region globalization for the compatible periodic cell.

This changes the numerical step selection, not the cell potential or its
independent final equilibrium/geometry/work checks.
"""
import numpy as np
from scipy import sparse


def _boundary(y,p,radius):
    a=float(p@p);b=float(y@p);yy=float(y@y);r2=radius*radius
    if not np.isfinite([a,b,yy,r2]).all() or a<=0 or radius<=0 or yy>r2*(1+1e-12):
        raise ValueError("unresolved trust boundary state")
    c=max(0.,r2-yy)
    disc=b*b+a*c
    if not np.isfinite(disc):
        raise ValueError("unresolved trust boundary discriminant")
    root=np.sqrt(disc)
    tau=c/(root+b) if b>=0 and root+b>0 else (root-b)/a
    x=y+tau*p
    if not np.isfinite(x).all() or tau<0 or np.linalg.norm(x)>radius*(1+1e-10):
        raise ValueError("unresolved trust boundary step")
    return x


def _steihaug(A,b,pre,radius,rtol,maxiter=900):
    """Truncated preconditioned CG in the current scaled Euclidean ball."""
    y=np.zeros_like(b);r=b.copy();z=pre(r);p=-z
    base=np.linalg.norm(b);rz=float(r@z)
    if not np.isfinite([base,rz,radius,rtol]).all() or base<=0 or rz<=0 or radius<=0 or rtol<=0:
        raise ValueError("unresolved trust preconditioner or radius")
    for i in range(maxiter):
        Ap=A@p;curv=float(p@Ap)
        if not np.isfinite(curv):
            raise ValueError("nonfinite trust curvature")
        if curv<=0:
            return _boundary(y,p,radius),"negative",i+1
        alpha=rz/curv;trial=y+alpha*p
        if not np.isfinite(trial).all():
            raise ValueError("nonfinite trust trial")
        if np.linalg.norm(trial)>=radius:
            return _boundary(y,p,radius),"boundary",i+1
        y=trial;r=r+alpha*Ap
        rel=np.linalg.norm(r)/base
        if rel<=rtol:
            return y,"interior",i+1
        z=pre(r);next_rz=float(r@z)
        if not np.isfinite(next_rz) or next_rz<=0:
            raise ValueError("trust preconditioner is not resolved positive")
        p=-z+(next_rz/rz)*p;rz=next_rz
    return y,"truncated",maxiter


# Large periodic cells require a hierarchy that does not split the six
# coordinates of a physical station. The original smaller and finite paths
# remain unchanged. This internal choice creates no new API or physics.
_SPATIAL_REFERENCE_MIN_COORDINATES=400000


def _spatial_reference_aggregation(cell,A,limit):
    if not cell._uses_periodic_block_coordinates() or cell.n!=6*cell.groups-3:
        raise ValueError("unresolved spatial periodic coordinate mapping")
    first=np.full(cell.groups,len(cell.owner),dtype=np.int64)
    np.minimum.at(first,cell.owner,np.arange(len(cell.owner)))
    if np.any(first==len(cell.owner)):
        raise ValueError("unresolved spatial periodic station inventory")
    positions=cell.refp[first]*cell.ls
    fractional=np.linalg.solve(cell.C,positions.T).T%1.
    if not np.isfinite(fractional).all():
        raise ValueError("unresolved spatial periodic station coordinates")
    # Target roughly 85 stations per occupied box; the bounded graph
    # preflight below rejects unexpected topology or clustering fill.
    bins=max(2,min(12,int(round((cell.groups/85.)**(1/3)))))
    keys=np.minimum((fractional*bins).astype(np.int64),bins-1)
    _,labels=np.unique(keys,axis=0,return_inverse=True)
    count=int(labels.max()+1)
    row=np.arange(cell.n,dtype=np.int32)
    col=labels[(row+3)//6].astype(np.int32)
    agg=sparse.csr_array((np.ones(cell.n),(row,col)),shape=(cell.n,count))
    # P's one Jacobi smoothing pass can couple only across nonzero A
    # entries. A_c=P.T@A@P therefore spans at most three aggregate hops.
    # Bound the first two levels before allocating numerical hierarchy.
    pattern=sparse.csr_array((np.ones(A.nnz,dtype=bool),A.indices,A.indptr),shape=A.shape)
    indicator=agg.astype(bool)
    links=(pattern@indicator).tocsr()
    graph=(indicator.T@links).tocsr()
    graph3=(graph@graph@graph).tocsr()
    bound=A.nnz+12*links.nnz+36*graph3.nnz
    if bound>limit:
        raise ValueError("spatial reference preconditioner first-level resource bound")
    return agg,bound


def _finite_spatial_aggregation(cell,A,limit):
    """Physical station aggregation for a finite welded-coordinate fallback."""
    if cell._uses_periodic_block_coordinates() or not cell._uses_compatible_block_coordinates():
        raise ValueError("finite spatial coordinate mapping")
    free=np.asarray(cell.free)
    if free.shape!=(cell.groups,6) or free.dtype!=bool or int(free.sum())!=cell.n:
        raise ValueError("finite spatial free coordinate mapping")
    first=np.full(cell.groups,len(cell.owner),dtype=np.int64)
    np.minimum.at(first,cell.owner,np.arange(len(cell.owner)))
    if np.any(first==len(cell.owner)):
        raise ValueError("unresolved finite station inventory")
    positions=cell.refp[first];lo=positions.min(0);span=np.ptp(positions,axis=0)
    fractional=np.divide(positions-lo,span,out=np.zeros_like(positions),where=span>0)
    if not np.isfinite(fractional).all():raise ValueError("unresolved finite spatial coordinates")
    stations=np.flatnonzero(free.ravel())//6
    bins=max(2,min(12,int(round((cell.groups/32.)**(1/3)))))
    keys=np.minimum((fractional*bins).astype(np.int64),bins-1)
    _,labels=np.unique(keys[stations],axis=0,return_inverse=True)
    count=int(labels.max()+1);row=np.arange(cell.n,dtype=np.int32)
    agg=sparse.csr_array((np.ones(cell.n),(row,labels.astype(np.int32))),shape=(cell.n,count))
    pattern=sparse.csr_array((np.ones(A.nnz,dtype=bool),A.indices,A.indptr),shape=A.shape)
    indicator=agg.astype(bool);links=(pattern@indicator).tocsr();graph=(indicator.T@links).tocsr()
    graph3=(graph@graph@graph).tocsr();modes=cell.rigid.shape[1]
    bound=A.nnz+2*modes*links.nnz+modes*modes*graph3.nnz
    if bound>limit:raise ValueError("finite spatial hierarchy first-level resource bound")
    return agg


def _reference_preconditioner(cell,tensor):
    import pyamg
    _,_,_,H=cell.evaluate(np.zeros(cell.n),tensor(np.zeros((3,3))),True)
    diag=H.diagonal()
    if np.any(diag<=0) or not np.isfinite(diag).all():
        raise ValueError("unresolved reference trust tangent")
    D=1/np.sqrt(diag);Dh=sparse.diags(D);A=(Dh@H@Dh).tocsr()
    # The full hierarchy entry/complexity caps are unchanged.
    limit=42_000_000 if cell.n>180000 else 28_000_000
    options={}
    if cell.n>_SPATIAL_REFERENCE_MIN_COORDINATES and cell._uses_periodic_block_coordinates():
        agg,_=_spatial_reference_aggregation(cell,A,limit)
        options=dict(aggregate=[('predefined',{'AggOp':agg}),'standard'],
                     smooth=('jacobi',{'weighting':'local'}))
    ml=pyamg.smoothed_aggregation_solver(A,B=cell._amg_modes(D),
                                        symmetry="symmetric",max_coarse=120,**options)
    complexity=ml.operator_complexity()
    entries=sum(getattr(lev,name).nnz for lev in ml.levels for name in ("A","P","R") if hasattr(lev,name))
    if (not np.isfinite(complexity) or not 1<=complexity<=5 or entries>limit) and cell._uses_periodic_block_coordinates() and not options:
        # The default hierarchy exceeded its admission budget. Discard it
        # before trying the existing physical-coordinate aggregation.
        # No increase of complexity, entry, or convergence tolerances.
        del ml
        agg,_=_spatial_reference_aggregation(cell,A,limit)
        ml=pyamg.smoothed_aggregation_solver(A,B=cell._amg_modes(D),symmetry="symmetric",max_coarse=120,aggregate=[('predefined',{'AggOp':agg}),'standard'],smooth=('jacobi',{'weighting':'local'}))
        complexity=ml.operator_complexity();entries=sum(getattr(lev,name).nnz for lev in ml.levels for name in ("A","P","R") if hasattr(lev,name))
    if (not np.isfinite(complexity) or not 1<=complexity<=5 or entries>limit) and not cell._uses_periodic_block_coordinates() and cell._uses_compatible_block_coordinates():
        # An overfilled default hierarchy is discarded, not admitted.
        del ml
        agg=_finite_spatial_aggregation(cell,A,limit)
        ml=pyamg.smoothed_aggregation_solver(A,B=cell._amg_modes(D),symmetry="symmetric",max_coarse=120,aggregate=[('predefined',{'AggOp':agg}),'standard'],smooth=('jacobi',{'weighting':'local'}))
        complexity=ml.operator_complexity();entries=sum(getattr(lev,name).nnz for lev in ml.levels for name in ("A","P","R") if hasattr(lev,name))
    if not np.isfinite(complexity) or not 1<=complexity<=5 or entries>limit:
        raise ValueError("reference trust preconditioner exceeds resource limit")
    P=ml.aspreconditioner(cycle="V")
    if not np.isfinite(P@np.ones(cell.n)).all():
        raise ValueError("unresolved reference trust preconditioner")
    return D,P


def _minimize(cell,q,macro,tensor,rotation_limit, *, evaluate=None):
    """Shared energy-descending trust-region path; diagnostics belong to the owner."""
    if evaluate is None:
        evaluate=cell.evaluate
    q=q.copy()
    if not hasattr(cell,"_trust_reference"):
        cell._trust_reference=_reference_preconditioner(cell,tensor)
    D0,P0=cell._trust_reference
    radius=None;recent=[]
    for iteration in range(65):
        en,g,rel,H=evaluate(q,macro,True)
        if rel<1e-9:
            break
        if getattr(cell,"_adaptive_load",False):
            recent.append(rel)
            if iteration>=24 and rel>1e-7 and rel>.7*recent[-11]:
                raise ValueError("trust adaptive stagnation")
        diag=np.abs(H.diagonal())
        if np.any(diag<=0) or not np.isfinite(diag).all():
            raise ValueError("unresolved trust diagonal scaling")
        D=1/np.sqrt(diag);Dh=sparse.diags(D);A=(Dh@H@Dh).tocsr();b=D*g
        ratio=D0/D
        def pre(v):
            return ratio*(P0@(ratio*v))
        if radius is None:
            initial=np.linalg.norm(pre(b))
            if not np.isfinite(initial):
                raise ValueError("unresolved initial trust radius")
            radius=max(1e-8,min(10.,2*initial))
        rtol=min(1e-3,max(1e-8,.02*np.sqrt(rel)))
        for _ in range(24):
            y,kind,_=_steihaug(A,b,pre,radius,rtol)
            if kind=="negative":
                cell._trust_negative_trials+=1
            pred=-float(b@y+.5*y@(A@y));slope=float(b@y)
            if not np.isfinite(pred) or pred<=0 or slope>=0:
                cell._trust_rejected_trials+=1;radius*=.25
                continue
            trial=q+D*y
            if (not np.isfinite(trial).all() or
                    np.max(np.linalg.norm(cell.q_full(trial)[:,3:],axis=1))>=rotation_limit):
                cell._trust_rejected_trials+=1;radius*=.25
                continue
            try:
                en2,_,rel2=evaluate(trial,macro)
            except ValueError:
                # Out-of-domain trial only; old accepted state is untouched.
                cell._trust_rejected_trials+=1;radius*=.25
                continue
            actual=en-en2;rho=actual/pred
            near=abs(en2-en)<=1e-13*max(abs(en),1e-30) and rel2<.8*rel
            if rho<.25:
                radius*=.25
            elif rho>.75 and kind in ("negative","boundary"):
                radius=min(10.,2*radius)
            if (rho>.10 and actual>0) or near:
                q=trial
                break
            cell._trust_rejected_trials+=1
            if radius<1e-14:
                raise ValueError("trust radius exhausted")
        else:
            raise ValueError("trust acceptance exhausted")
    else:
        raise ValueError("trust equilibrium iteration limit")
    return q,en


def equilibrium(cell,q,macro,tensor,rotation_limit):
    q,en=_minimize(cell,q,macro,tensor,rotation_limit)
    stress,gfull,force,moment,physical_rel=cell._physical_equilibrium_diagnostics(q,macro)
    return q,en,stress,gfull,force,moment,physical_rel
