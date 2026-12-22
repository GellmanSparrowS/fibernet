# SPDX-License-Identifier: MIT
"""Experimental full-periodic voxel Stokes permeability in three dimensions.
Fixed Cartesian staircase pore with no-slip solid walls. Newtonian creeping
flow only; the tensor is permeability (m²), independent of viscosity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from inspect import signature
import numpy as np
from scipy.sparse import coo_matrix,block_diag,hstack
from scipy.sparse.linalg import LinearOperator,minres
from scipy.fft import rfftn,irfftn
from time import perf_counter
from numbers import Real
from fibernet.units import LENGTH_FACTORS
from ._periodic_pore_raster import rasterize_periodic_fiber_pore

__all__ = ["PeriodicVoxelPermeability", "solve_periodic_voxel_permeability",
           "rasterize_periodic_fiber_pore"]

_MINRES_USES_RTOL = "rtol" in signature(minres).parameters

def _winding(fluid):
    N=fluid.shape[0];nt=fluid.size;grid=np.arange(nt).reshape(fluid.shape)
    active=fluid.ravel();cells=np.flatnonzero(active)
    if not len(cells):raise ValueError("empty pore")
    neighbors=[np.roll(grid,-s,axis=a).ravel() for a in range(3) for s in (-1,1)]
    directions=[(s if a==0 else 0,s if a==1 else 0,s if a==2 else 0)for a in range(3)for s in (-1,1)]
    visited=np.zeros(nt,bool);lift=np.zeros((nt,3),np.int64);seen=[int(cells[0])];visited[seen[0]]=True
    cycles=set()
    for i in seen:
        x,y,z=map(int,lift[i])
        for neigh,(a,b,c) in zip(neighbors,directions):
            j=int(neigh[i])
            if not active[j]:continue
            q=(x+a,y+b,z+c)
            if not visited[j]:
                lift[j]=q;visited[j]=True;seen.append(j)
            else:
                d=(q[0]-int(lift[j,0]),q[1]-int(lift[j,1]),q[2]-int(lift[j,2]))
                if d!=(0,0,0):
                    if any(k%N for k in d):raise RuntimeError("invalid periodic lift")
                    cycles.add(tuple(k//N for k in d))
    if len(seen)!=len(cells):raise ValueError("only one connected periodic pore admitted")
    cycles=np.asarray(sorted(cycles),dtype=np.int64).reshape(-1,3)
    # Integer spanning set of cycle winding vectors, not independent axes assumption.
    return cycles,lift[cells]

def _integer_winding_rank(cycles):
    if len(cycles)==0:return 0
    a=tuple(map(int,cycles[0]));cross=None
    for v in cycles[1:]:
        b=tuple(map(int,v));c=(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
        if any(c):cross=c;break
    if cross is None:return 1
    return 3 if any(sum(int(v[i])*cross[i]for i in range(3))!=0 for v in cycles)else 2

class _System:
    def __init__(self,fluid,lengths_m):
        start=perf_counter()
        if np.ma.isMaskedArray(fluid) or not isinstance(fluid,np.ndarray) or fluid.dtype!=np.dtype(bool) or fluid.ndim!=3 or len(set(fluid.shape))!=1 or not 4<=fluid.shape[0]<=64:
            raise ValueError("a boolean cubic voxel array with 4–64 cells per axis is required")
        if np.ma.isMaskedArray(lengths_m):raise ValueError("masked lengths are not supported")
        raw=np.asarray(lengths_m,dtype=object)
        if raw.shape!=(3,)or any(not isinstance(x,Real)or isinstance(x,(bool,np.bool_))for x in raw):raise ValueError("three unmasked real cell lengths required")
        try:lengths=np.asarray(raw,dtype=float)
        except (ValueError,TypeError,OverflowError) as exc:raise ValueError("unrepresentable cell lengths")from exc
        if lengths.shape!=(3,) or not np.isfinite(lengths).all() or np.any(lengths<=0):raise ValueError("three finite positive cell lengths required")
        if fluid.all():raise ValueError("fully periodic fluid without a wall has no steady uniform drive")
        N=fluid.shape[0];nt=fluid.size;grid=np.arange(nt).reshape(fluid.shape);cells=np.flatnonzero(fluid.ravel());m=len(cells)
        cycles,lift=_winding(fluid)
        self.N=N;self.nt=nt;self.m=m;self.cycles=cycles;self.lift=lift;self.porosity=float(m/nt)
        Lref=float(max(lengths));L2=Lref*Lref;h=(lengths/Lref)/N
        if not np.isfinite(L2) or L2<=0:raise ValueError("unrepresentable cell scale")
        if min(lengths)/Lref<1/20:raise ValueError("cell aspect exceeds bounded 20:1 pilot")
        if np.any(h<=0) or not np.all(np.isfinite(1/h**2)) or not np.isfinite(4*np.sum(1/h**2)):raise ValueError("unrepresentable aspect ratio")
        self.h=h;self.L2=L2;self.lengths=lengths;self.Lref=Lref
        active=[];D=[];As=[]
        for k in range(3):
            idx=np.flatnonzero((fluid&np.roll(fluid,1,axis=k)).ravel());nv=len(idx);mp=np.full(nt,-1,int);mp[idx]=np.arange(nv);active.append(idx)
            # Diagonal row accumulation replaces lists of per-missing-face duplicate entries.
            diag=np.full(nv,2*np.sum(1/h**2));rr=[np.arange(nv)];cc=[np.arange(nv)];vv=[diag]
            for a in range(3):
                for shift in (-1,1):
                    near=np.roll(grid,shift,axis=a).ravel()[idx];mask=mp[near]>=0
                    rr.append(np.flatnonzero(mask));cc.append(mp[near[mask]]);vv.append(np.full(mask.sum(),-1/h[a]**2))
                    if a!=k:diag[~mask]+=1/h[a]**2
            As.append(coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(nv,nv)).tocsr())
            right=np.roll(grid,-1,axis=k).ravel()[cells];left=cells
            rr=[];cc=[];vv=[]
            for face,sign in ((right,1/h[k]),(left,-1/h[k])):
                mask=mp[face]>=0;rr.append(np.flatnonzero(mask));cc.append(mp[face[mask]]);vv.append(np.full(mask.sum(),sign))
            D.append(coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(m,nv)).tocsr())
        self.active=active;self.offsets=np.r_[0,np.cumsum([len(x)for x in active])]
        self.B=hstack(D,format="csr");self.A=block_diag(As,format="csr");self.nv=self.A.shape[0]
        nv=self.nv
        def matrix(x):
            u=x[:nv];p=x[nv:]
            return np.r_[self.A@u+self.B.T@p,self.B@u]
        self.operator=LinearOperator((nv+m,nv+m),matvec=matrix,dtype=float)
        k1=4*np.sin(np.pi*np.fft.fftfreq(N))**2/h[0]**2;k2=4*np.sin(np.pi*np.fft.fftfreq(N))**2/h[1]**2;k3=4*np.sin(np.pi*np.fft.rfftfreq(N))**2/h[2]**2
        symbol=k1[:,None,None]+k2[None,:,None]+k3[None,None,:];symbol[0,0,0]=min(k1[1],k2[1],k3[1])
        if not np.isfinite(symbol).all() or np.any(symbol<=0):raise ValueError("invalid preconditioner spectrum")
        def precond(x):
            out=np.empty_like(x)
            for k in range(3):
                z=np.zeros(nt);z[active[k]]=x[self.offsets[k]:self.offsets[k+1]]
                y=irfftn(rfftn(z.reshape((N,)*3))/symbol,s=(N,)*3).ravel()
                out[self.offsets[k]:self.offsets[k+1]]=y[active[k]]
            out[nv:]=x[nv:]
            return out
        self.preconditioner=LinearOperator((nv+m,nv+m),matvec=precond,dtype=float)
        self.assembly_s=perf_counter()-start
    def solve_axis(self,axis,*,face_output=None):
        if type(axis) is not int or not 0<=axis<3:raise ValueError("axis must be 0, 1 or 2")
        start=perf_counter();nv=self.nv;m=self.m;A=self.A;B=self.B;h=self.h
        F=np.zeros(nv);F[self.offsets[axis]:self.offsets[axis+1]]=1
        if not np.any(self.cycles[:,axis]):
            p=-(self.lift[:,axis]-self.lift[0,axis])*h[axis]
            res=float(np.linalg.norm(B.T@p-F)/max(np.linalg.norm(F),1.))
            if not np.isfinite(res)or res>1e-12:raise RuntimeError("zero-flow gradient failed")
            return np.zeros(3),dict(iterations=0,zero_exact=True,residual=res,div_relative=0.,seconds=perf_counter()-start)
        count=[0];attempts=[]
        def cb(_):count[0]+=1
        rhs=np.r_[F,np.zeros(m)];initial=None
        # Preconditioned MINRES stopping alone does not certify physical
        # incompressibility. One bounded tighter warm retry keeps the same
        # original force/divergence/power criteria.
        for tol in (1e-12,1e-14):
            before=count[0]
            kwargs={"rtol" if _MINRES_USES_RTOL else "tol":tol}
            xx,info=minres(self.operator,rhs,M=self.preconditioner,maxiter=2000,callback=cb,x0=initial,**kwargs)
            if xx.shape!=(nv+m,)or not np.isfinite(xx).all():raise RuntimeError("invalid saddle solution")
            u=xx[:nv];p=xx[nv:];umax=float(np.max(abs(u)));div=float(np.max(abs(B@u)));res=float(np.linalg.norm(A@u+B.T@p-F)/np.linalg.norm(F))
            divrel=div/umax if umax>0 else np.inf;power=float(u@F*np.prod(h));energy=float(u@(A@u)*np.prod(h))
            good=not info and np.isfinite([res,div,divrel,power,energy]).all()and power>0 and res<=1e-8 and div<=1e-8 and divrel<=1e-7 and abs(energy-power)<=1e-8*power
            attempts.append(dict(rtol=tol,iterations=count[0]-before,info=info,residual=res,div_relative=divrel))
            if good:break
            if not np.isfinite([res,div,power,energy]).all()or info<0:raise RuntimeError("non-finite or invalid solve")
            initial=xx
        else:raise RuntimeError(("physical residual",attempts,res,div,divrel,power,energy))
        flux=[];mean=np.empty(3)
        for k in range(3):
            z=np.zeros(self.nt);z[self.active[k]]=u[self.offsets[k]:self.offsets[k+1]];z=z.reshape((self.N,)*3);mean[k]=z.mean()
            flux.append(np.mean(z,axis=tuple(a for a in range(3)if a!=k)))
            if face_output is not None:
                # Same accepted solve; retain each active lower-face value
                # in physical mobility units. Fluid components are disjoint.
                target=face_output[k,axis].ravel()
                idx=self.active[k]
                if np.any(target[idx]!=0):
                    raise RuntimeError("overlapping periodic fluid face components")
                with np.errstate(over="ignore",invalid="ignore"):
                    values=u[self.offsets[k]:self.offsets[k+1]]*self.L2
                if not np.isfinite(values).all():
                    raise ValueError("unrepresentable face mobility")
                target[idx]=values
        if mean[axis]<=0:raise RuntimeError("positive permeability required")
        # Check longitudinal AND transverse cap consistency with common physical flow scale.
        spread=max(float(np.ptp(y))for y in flux)/mean[axis]
        if not np.isfinite(spread)or spread>1e-7:raise RuntimeError(("plane flux mismatch",spread))
        return mean,dict(iterations=count[0],attempts=attempts,zero_exact=False,residual=res,div_relative=divrel,energy_relative=abs(power-energy)/power,plane_flux_relative=spread,seconds=perf_counter()-start)
def _evaluate_one_component(fluid,lengths_m,*,face_output=None):
    """Return numerical tensor in m², validated diagnostics for fixed voxel mask."""
    system=_System(fluid,lengths_m);columns=[];diagnostics=[]
    for axis in range(3):
        k,d=system.solve_axis(axis,face_output=face_output);columns.append(k);diagnostics.append(d)
    K=np.array(columns).T
    scale=float(np.linalg.norm(K))
    reciprocity=float(np.linalg.norm(K-K.T)/scale)if scale>0 else 0.
    eig=np.linalg.eigvalsh((K+K.T)/2)
    # Negative tiny eigenvalues are roundoff only; do not hide asymmetry.
    if not np.isfinite(K).all()or reciprocity>1e-7 or (scale>0 and eig[0]<-1e-7*scale):raise RuntimeError(("tensor reciprocity/passivity",reciprocity,eig.tolist()))
    # A cycle winding set spans the physically admissible mean flux directions;
    # validate no flux outside that subspace with dimensionless physical lengths.
    winding=(system.cycles*(system.lengths/system.Lref)).T
    if winding.shape[1]:
        U,s,_=np.linalg.svd(winding,full_matrices=(winding.shape[1]<3));rank=_integer_winding_rank(system.cycles)
        if s[rank-1]<=1e-12*s[0]:raise RuntimeError("unresolved physical winding basis")
    else:U=np.eye(3);rank=0
    forbidden=float(np.linalg.norm(U[:,rank:].T@K)/scale)if scale>0 else 0.
    if not np.isfinite(forbidden)or forbidden>1e-7:raise RuntimeError(("inconsistent winding subspace",forbidden))
    if rank and np.linalg.eigvalsh(U[:,:rank].T@((K+K.T)/2)@U[:,:rank])[0]<=16*np.finfo(float).eps*scale:raise RuntimeError("unresolved positive winding conductivity")
    out=K*system.L2
    if not np.isfinite(out).all() or np.any((np.diag(K)>0)&(np.diag(out)<=0)):raise ValueError("unrepresentable tensor")
    return out,dict(porosity=system.porosity,n_velocity=system.nv,n_pressure=system.m-1,winding_rank=rank,winding_cycles=system.cycles.tolist(),reciprocity_relative=reciprocity,forbidden_flux_relative=forbidden,assembly_s=system.assembly_s,axes=diagnostics)

def _evaluate_components(fluid,lengths_m,*,return_face_mobility=False):
    """Private reference for disconnected periodic pores.
    Components use individually balanced pressure gauges; permeability uses
    total cell volume, so disjoint component tensors add exactly.
    """
    from scipy.sparse.csgraph import connected_components
    if np.ma.isMaskedArray(fluid)or not isinstance(fluid,np.ndarray)or fluid.dtype!=np.dtype(bool)or fluid.ndim!=3 or len(set(fluid.shape))!=1 or not 4<=fluid.shape[0]<=64:raise ValueError("bounded boolean cubic grid required")
    # Run identical axis unit/type validation even for zero-flow components.
    if np.ma.isMaskedArray(lengths_m):raise ValueError("masked lengths")
    raw=np.asarray(lengths_m,dtype=object)
    if raw.shape!=(3,)or any(not isinstance(x,Real)or isinstance(x,(bool,np.bool_))for x in raw):raise ValueError("real lengths required")
    try:lengths=np.asarray(raw,float)
    except (ValueError,TypeError,OverflowError) as exc:raise ValueError("unrepresentable cell lengths")from exc
    if not np.isfinite(lengths).all() or np.any(lengths<=0):
        raise ValueError("invalid bounded cell")
    maximum=float(np.max(lengths));square=maximum*maximum
    if not np.isfinite(square) or square<=0 or float(np.min(lengths))/maximum<1/20:
        raise ValueError("invalid bounded cell")
    if fluid.all()or not fluid.any():raise ValueError("empty or wall-free pore")
    N=fluid.shape[0];cells=np.flatnonzero(fluid.ravel());grid=np.arange(fluid.size).reshape(fluid.shape);mp=np.full(fluid.size,-1,int);mp[cells]=np.arange(len(cells))
    rr=[];cc=[]
    for a in range(3):
        j=mp[np.roll(grid,-1,axis=a).ravel()[cells]];ok=j>=0;rr.append(np.flatnonzero(ok));cc.append(j[ok])
    rr=np.concatenate(rr);cc=np.concatenate(cc)
    _,lab=connected_components(coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(cells),len(cells))),directed=False)
    counts=np.bincount(lab);K=np.zeros((3,3));parts=[]
    faces=np.zeros((3,3,N,N,N)) if return_face_mobility else None
    for i,size in enumerate(counts):
        # A nontrivial winding cycle must visit at least N vertices before returning.
        # Thus tiny pockets cannot carry macroscopic flux; no pressure solve needed.
        if size<N:
            parts.append(dict(cells=int(size),winding_rank=0,exact_closed=True));continue
        m=np.zeros(fluid.size,bool);m[cells[lab==i]]=True;m=m.reshape(fluid.shape)
        Ki,diag=_evaluate_one_component(m,lengths,face_output=faces)
        K+=Ki
        parts.append(dict(cells=int(size),tensor_m2=Ki.tolist(),**diag))
    if not np.isfinite(K).all():raise ValueError("unrepresentable summed tensor")
    if faces is not None:
        # Sum scaled values safely, then check their whole-cell average against
        # the independently accumulated permeability before exposing a field.
        scale=float(np.max(np.abs(K)))
        face_scale=float(np.max(np.abs(faces)))
        if scale==0:
            if face_scale!=0:raise RuntimeError("nonzero field for zero permeability")
        else:
            if not np.isfinite(face_scale) or face_scale==0:
                raise RuntimeError("unrepresentable face field")
            mean=(faces/face_scale).mean(axis=(2,3,4))
            with np.errstate(over="ignore",invalid="ignore"):
                scaled_mean=mean*(face_scale/scale)
            if not np.isfinite(scaled_mean).all() or np.max(np.abs(scaled_mean-K/scale))>1e-12:
                raise RuntimeError("face mobility does not reproduce whole-cell permeability")
    return K,dict(components=len(counts),counts=counts.tolist(),porosity=float(fluid.mean()),parts=parts,face_mobility_m2=faces)


@dataclass(frozen=True)
class PeriodicVoxelPermeability:
    """Whole-cell SI permeability and finite-volume numerical diagnostics.

    Component arrays share the same connected-component ordering. Maximum
    diagnostics cover the solved components and load directions; closed
    components contribute exact zero macroscopic flow and no flow-solve error.
    These are discrete numerical checks, not geometric precision estimates.
    """
    permeability_m2: np.ndarray
    porosity: float
    component_cell_counts: tuple[int, ...]
    component_winding_ranks: tuple[int, ...]
    component_permeability_m2: np.ndarray
    max_momentum_relative_residual: float
    max_dimensionless_divergence_relative: float
    max_energy_relative_error: float
    max_plane_flux_relative_error: float
    max_reciprocity_relative_error: float
    schema: str = field(default="fibernet.periodic_voxel_permeability/1",init=False)
    face_mobility_m2: Optional[np.ndarray] = None


def solve_periodic_voxel_permeability(fluid, cell_lengths, *, length_unit, return_face_mobility=False):
    """Solve the three-axis permeability of a fixed periodic voxel pore.

    fluid is a cubic boolean ndarray, True for fluid, with 4–64 cells
    per axis. cell_lengths are three positive orthogonal period lengths,
    with explicit length_unit. Aspect ratios are bounded to 20:1. A wholly
    empty or wall-free fluid domain is not admitted. All components are
    retained; non-winding components give zero macroscopic flow and every
    component is normalized by the same whole-cell volume.

    Steady incompressible Newtonian Stokes with staggered Cartesian staircase
    walls, not fitted CAD or transient/coupled flow. Darcy superficial velocity
    is minus permeability times pressure gradient divided by viscosity.
    Tensor columns correspond to x, y, z drivers; no post-hoc symmetrization.
    Algebraic convergence does not certify geometric resolution.

    Set return_face_mobility=True to retain the (3, 3, N, N, N) staggered
    face mobility response in m², indexed by velocity component, driver axis,
    and the periodic cell indices of its lower face. The inactive faces are
    zero. Whole-cell means reproduce permeability. Contract with a signed
    driver -grad(p)/viscosity (1/(m·s)) to obtain face velocities (m/s).
    The field is a discrete no-slip Stokes response, not a fitted surface
    velocity or cell-centered vector field; the default avoids this storage.
    """
    if type(return_face_mobility) is not bool:
        raise ValueError("return_face_mobility must be bool")
    if not isinstance(length_unit,str)or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit cell length unit required")
    if np.ma.isMaskedArray(cell_lengths):raise ValueError("masked lengths")
    raw=np.asarray(cell_lengths,dtype=object)
    if raw.shape!=(3,)or any(not isinstance(x,Real)or isinstance(x,(bool,np.bool_))for x in raw):
        raise ValueError("three finite positive real cell lengths required")
    try:lengths=np.asarray(raw,float)*LENGTH_FACTORS[length_unit]
    except (TypeError,ValueError,OverflowError)as exc:raise ValueError("unrepresentable cell lengths")from exc
    K,diag=_evaluate_components(fluid,lengths,return_face_mobility=return_face_mobility)
    parts=diag["parts"];ranks=tuple(p["winding_rank"]for p in parts)
    Ks=np.asarray([p.get("tensor_m2",np.zeros((3,3)))for p in parts],float)
    axes=[a for p in parts for a in p.get("axes",())]
    def maxdiag(field):return max((a.get(field,0.)for a in axes),default=0.)
    def freeze(a):return np.frombuffer(np.asarray(a,dtype=float).tobytes(),dtype=float).reshape(np.shape(a))
    return PeriodicVoxelPermeability(freeze(K),diag["porosity"],tuple(diag["counts"]),ranks,freeze(Ks),
        maxdiag("residual"),maxdiag("div_relative"),maxdiag("energy_relative"),maxdiag("plane_flux_relative"),
        max((p.get("reciprocity_relative",0.)for p in parts),default=0.),
        face_mobility_m2=freeze(diag["face_mobility_m2"]) if return_face_mobility else None)
