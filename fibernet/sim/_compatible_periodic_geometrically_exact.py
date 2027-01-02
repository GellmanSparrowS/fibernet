# SPDX-License-Identifier: MIT
"""Experimental compatible-coordinate solver of the shared periodic beam energy.

Used by the optional compatible periodic backend. Requires torch on CPU; no global torch
configuration is changed. Each ordered load level is independently equilibrated.
"""
import logging
import numpy as np
from scipy.sparse import bsr_matrix, coo_matrix, diags
from collections.abc import Mapping
from numbers import Integral
from scipy.sparse.linalg import splu, cg
from scipy.spatial.transform import Rotation
import torch

from ._ge_periodic_input import prepare, VOIGT
from ._ge_frame_common import _MAX_FRAME_EDGES,_MAX_NATIVE_SEGMENTS
from fibernet.core.structure_graph import StructureGraph
from ._ge_periodic_reference import _ReferenceCell, reference_result, _edge_energy_components
from ._ge_compatible_tangent import _xi
from ._geometric_reference import left_jacobian
from ._ge_periodic_tangent import condensed_tangent

_MAX_ROTATION = 1.3
_MAX_ITERATIONS = 12


def _tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cpu")


def _skew(v):
    x,y,z=v.unbind(-1);o=torch.zeros_like(x)
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(v.shape[:-1]+(3,3))


def _rotation_delta(w):
    """Rodrigues rotation minus identity without subtracting nearly equal matrices."""
    K=_skew(w);th2=(w*w).sum(-1);th=torch.sqrt(torch.clamp(th2,min=1e-30))
    a=torch.where(th2<1e-8,1-th2/6+th2**2/120-th2**3/5040,torch.sin(th)/th)
    b=torch.where(th2<1e-8,.5-th2/24+th2**2/720-th2**3/40320,2*(torch.sin(.5*th)/th)**2)
    return a[...,None,None]*K+b[...,None,None]*(K@K)


def _strain(q,d,R,macro):
    q=q.reshape(2,6)
    da,db=_rotation_delta(q[:,3:]).unbind(0)
    D=R.T@(da.T+db+da.T@db)@R
    v=.5*torch.stack((D[2,1]-D[1,2],D[0,2]-D[2,0],D[1,0]-D[0,1]))
    s2=(v*v).sum();sn=torch.sqrt(torch.clamp(s2,min=1e-30));cs=1+.5*torch.trace(D)
    theta=torch.atan2(sn,cs)
    ratio=torch.where((s2<1e-10)&(cs>0),1+s2/6+3*s2*s2/40,theta/sn)
    phi=v*ratio;th2=(phi*phi).sum();th=torch.sqrt(torch.clamp(th2,min=1e-30))
    # The subtraction in the cotangent form loses significant digits at
    # small angles. The convergent even series through theta^8 avoids that
    # cancellation up through 0.1 rad (next term < 1e-18). Both forms are
    # the same inverse left Jacobian coefficient.
    series=1/12+th2*(1/720+th2*(1/30240+th2*(1/1209600+th2/47900160)))
    coef=torch.where(th2<.01,series,
                     (1-.5*th/torch.tan(.5*th))/torch.clamp(th2,min=1e-30))
    du=macro@d+q[1,:3]-q[0,:3]
    y0=R.T@d; yd=R.T@(da.T@d+du+da.T@du)
    y=y0+yd;cross=torch.linalg.cross(phi,y)
    return torch.cat((yd-.5*cross+coef*torch.linalg.cross(phi,cross),phi))


def _energy(q,d,R,diag,macro):
    z=_strain(q,d,R,macro)
    return .5*(diag*z*z).sum()


_GRAD=torch.func.vmap(torch.func.grad(_energy),in_dims=(0,0,0,0,None))
_HESS=torch.func.vmap(torch.func.hessian(_energy),in_dims=(0,0,0,0,None))
_ENERGY=torch.func.vmap(_energy,in_dims=(0,0,0,0,None))
_MACRO_GRAD=torch.func.vmap(torch.func.grad(_energy,argnums=4),in_dims=(0,0,0,0,None))

def _gradient_with_value(q,d,R,diag,macro):
    g,e=torch.func.grad_and_value(_energy)(q,d,R,diag,macro)
    return g,(g,e)


# Reverse-over-reverse reuses the same element gradient and energy as
# auxiliary outputs while forming the 12-by-12 tangent.  Keep the outer
# element batch bounded; no global tape or changed physical potential.
_ELASTIC_EGH_REFERENCE=torch.func.vmap(
    torch.func.jacrev(_gradient_with_value,has_aux=True),
    in_dims=(0,0,0,0,None))


def _relative_translation_energy(x,d,R,diag):
    # The same potential is invariant under a common translation.
    # x contains the total relative translation and the two rotations.
    q=torch.cat((torch.zeros_like(x[:3]),x[3:6],x[:3],x[6:9]))
    return _energy(q,d,R,diag,torch.zeros_like(R))


def _relative_gradient_with_value(x,d,R,diag):
    g,e=torch.func.grad_and_value(_relative_translation_energy)(x,d,R,diag)
    return g,(g,e)


_RELATIVE_EGH=torch.func.vmap(torch.func.jacrev(_relative_gradient_with_value,has_aux=True))
_RELATIVE_INDEX=torch.tensor([0,1,2,3,4,5,0,1,2,6,7,8],dtype=torch.int64,device="cpu")
_RELATIVE_SIGN=torch.tensor([-1.,-1.,-1.,1.,1.,1.,1.,1.,1.,1.,1.,1.],dtype=torch.float64,device="cpu")


def _ELASTIC_EGH(q,d,R,diag,macro):
    """Exact 9-coordinate AD and fixed reconstruction of all 12 local DOFs."""
    # Preserve the original floating-point operation order for du.
    du=(macro@d[...,None])[...,0]+q[:,6:9]-q[:,:3]
    x=torch.cat((du,q[:,3:6],q[:,9:12]),dim=1)
    H,(g,e)=_RELATIVE_EGH(x,d,R,diag)
    i=_RELATIVE_INDEX;s=_RELATIVE_SIGN
    return H[:,i[:,None],i[None,:]]*(s[:,None]*s[None,:]),(g[:,i]*s,e)




def _ELASTIC_REFERENCE_EGH(d,R,diag):
    """Exact stress-free tangent for the native relative screw potential.

    At zero relative translation, rotations and macro gradient, the strain
    vanishes and the Hessian is J.T @ diag @ J. The linear strain differential
    follows the stored reference frame without assuming numerical
    orthogonality. If C maps ax(R.T @ skew(w) @ R)=C @ w,
    C is the transpose of the cofactor matrix of R. With
    B=0.5*skew(R.T@d)@C and D=R.T@skew(d), the translational
    differential is R.T@du+(D-B)@wa+B@wb; rotation is C@(wb-wa).
    Nonzero states continue through the original AD evaluation.
    """
    Rt=R.transpose(1,2);a,b,c=R.unbind(dim=2)
    C=torch.stack((torch.linalg.cross(b,c),torch.linalg.cross(c,a),
                   torch.linalg.cross(a,b)),dim=1)
    D=Rt@_skew(d);y0=(Rt@d[...,None])[...,0];B=.5*(_skew(y0)@C)
    J=torch.zeros((len(d),6,9),dtype=d.dtype,device=d.device)
    J[:,:3,:3]=Rt;J[:,:3,3:6]=D-B;J[:,:3,6:]=B
    J[:,3:,3:6]=-C;J[:,3:,6:]=C
    H=J.transpose(1,2)@(diag[:,:,None]*J)
    i=_RELATIVE_INDEX;s=_RELATIVE_SIGN
    g=torch.zeros((len(d),12),dtype=d.dtype,device=d.device)
    e=torch.zeros(len(d),dtype=d.dtype,device=d.device)
    return H[:,i[:,None],i[None,:]]*(s[:,None]*s[None,:]),(g,e)


# Select the fixed 6-DOF block workspace only at sizes where repeated scalar
# COO triplets are a meaningful memory cost. Small and specialized cells
# retain the existing scalar assembly.
_PERIODIC_BLOCK_MIN_SEGMENTS=16000


class _PeriodicBlockWorkspace:
    """Symbolic sparse group-pair incidence, reused across elastic tangents."""

    def __init__(self,cell):
        groups=cell.groups
        ends=cell.owner[cell.pairs]
        free=getattr(cell,"free",None)
        if free is None:
            free=np.arange(3,6*groups,dtype=np.int64)
        else:
            if free.shape!=(groups,6) or free.dtype!=bool:
                raise ValueError("unresolved compatible block coordinate mapping")
            free=np.flatnonzero(free.ravel())
        if getattr(cell,"free",None) is None:
            expected=(6*ends[:,:,None]+np.arange(6)).reshape(-1,12)-3
        else:
            mapping=np.full(6*groups,-1,dtype=np.int64)
            mapping[free]=np.arange(len(free))
            expected=mapping[(6*ends[:,:,None]+np.arange(6)).reshape(-1,12)]
        if cell.n!=len(free) or not np.array_equal(cell.indices,expected):
            raise ValueError("unresolved compatible block coordinate mapping")
        self.free=free
        # Every local 12x12 Hessian contributes four 6x6 blocks.  Sort only
        # these group pairs, not all 144 scalar coordinates per element.
        keys=(ends[:,:,None].astype(np.int64)*groups+ends[:,None,:]).ravel()
        u,inv=np.unique(keys,return_inverse=True)
        if not u.size or u.size>np.iinfo(np.int32).max:
            raise ValueError("unresolved periodic block budget")
        self.slots=inv.reshape(-1,4).astype(np.int32)
        self.cols=(u%groups).astype(np.int32)
        self.ptr=np.r_[0,np.cumsum(np.bincount(u//groups,minlength=groups))].astype(np.int32)
        self.groups=groups

    def values(self):
        return np.zeros((len(self.cols),6,6))

    def add(self,value,b,H):
        local=H.reshape(-1,2,6,2,6).transpose(0,1,3,2,4).reshape(-1,6,6)
        # Unbuffered add is required for repeated group pairs (including
        # periodic self-images, multiple edges, and diagonal contributions).
        np.add.at(value,self.slots[b].ravel(),local)

    def finish(self,value):
        # Anchor's first three translation coordinates are the only removed
        # slots for the periodic cell.  Keep this exactly the prior gauge.
        matrix=bsr_matrix((value,self.cols,self.ptr),
                          shape=(6*self.groups,6*self.groups)).tocsr()
        if np.array_equal(self.free,np.arange(3,6*self.groups)):
            return matrix[3:,3:]
        return matrix[self.free][:,self.free]


class _Cell(_ReferenceCell):
    def __init__(self,data,*,chunk_size=None,iterative=False,max_coordinates=6150,shear_formulation="screw",globalization="line-search",_segment_counts=None,adaptive_load=False,checkpoint_dir=None):
        super().__init__(data,max_coordinates=max_coordinates,shear_formulation=shear_formulation,_segment_counts=_segment_counts)
        if chunk_size is not None and (type(chunk_size) is not int or not 16<=chunk_size<=2048):
            raise ValueError("bounded compatible element batch")
        if iterative and chunk_size is None:
            raise ValueError("iterative mechanics requires bounded batches")
        self._chunk_size=chunk_size;self._iterative=iterative
        if type(globalization) is not str or globalization not in ("line-search","trust-region"):
            raise ValueError("unknown compatible globalization")
        self._globalization=globalization
        if type(adaptive_load) is not bool or (adaptive_load and globalization!="trust-region"):
            raise ValueError("adaptive load requires compatible trust-region equilibrium")
        self._adaptive_load=adaptive_load
        self._checkpoint_dir=checkpoint_dir
        self._accepted_load_fractions=()
        self._trust_negative_trials=0
        self._trust_rejected_trials=0
        self._preconditioner=None;self._iterative_diagnostics=[]
        self.DT=_tensor(self.d);self.RT=_tensor(self.R);self.KT=_tensor(self.K)
        self._energy=_ENERGY;self._grad=_GRAD;self._hess=_HESS;self._macro_grad=_MACRO_GRAD

    def q_full(self,q):
        return np.r_[np.zeros(3),q].reshape(self.groups,6)

    def local(self,q):
        return _tensor(self.q_full(q)[self.owner[self.pairs]].reshape(len(self.pairs),12))

    def _batches(self):
        n=len(self.pairs)
        size=self._chunk_size or n
        return (slice(a,min(n,a+size)) for a in range(0,n,size))

    def _batch_operators(self,b):
        """Local potential operators for the same contiguous element slice."""
        return self._energy,self._grad,self._hess,self._macro_grad

    def _local_gradient(self,l,macro):
        if self._chunk_size is None:
            return self._grad(l,self.DT,self.RT,self.KT,macro).detach().numpy()
        return np.concatenate([self._batch_operators(b)[1](l[b],self.DT[b],self.RT[b],self.KT[b],macro).detach().numpy() for b in self._batches()])

    def _local_macro_gradient(self,l,macro):
        if self._chunk_size is None:
            return self._macro_grad(l,self.DT,self.RT,self.KT,macro).detach().numpy().sum(axis=0)
        out=np.zeros((3,3))
        for b in self._batches():
            out+=self._batch_operators(b)[3](l[b],self.DT[b],self.RT[b],self.KT[b],macro).detach().numpy().sum(axis=0)
        return out

    def _uses_periodic_block_coordinates(self):
        return type(self) is _Cell

    def _uses_compatible_block_coordinates(self):
        return self._uses_periodic_block_coordinates()

    def _evaluate_batched(self,q,macro,hessian):
        l=self.local(q);energy=0.;local_norm2=0.;g=np.zeros(self.n)
        # Only the identically stress-free reference is eligible. Preserve
        # AD for finite rotations, displacement or macro strain of any size.
        reference=(hessian and type(self) is _Cell and not np.any(q)
                   and isinstance(macro,torch.Tensor) and macro.shape==(3,3)
                   and macro.dtype==torch.float64 and macro.device.type=="cpu"
                   and not bool(torch.any(macro)))
        blocks=None
        if hessian:
            if self._uses_compatible_block_coordinates() and len(self.pairs)>=_PERIODIC_BLOCK_MIN_SEGMENTS:
                if not hasattr(self,"_periodic_blocks"):
                    self._periodic_blocks=_PeriodicBlockWorkspace(self)
                blocks=self._periodic_blocks;values=blocks.values()
            else:
                # Bounded scalar triplets for arbitrary coordinate mappings.
                count=len(self.pairs)*144
                rr=np.empty(count,dtype=np.int32);cc=np.empty(count,dtype=np.int32);vv=np.empty(count)
                cursor=0
        for b in self._batches():
            qloc=l[b];D=self.DT[b];R=self.RT[b];K=self.KT[b]
            energy_op,grad_op,hess_op,_=self._batch_operators(b)
            fused=hessian and energy_op is _ENERGY and grad_op is _GRAD and hess_op is _HESS
            if fused:
                H,(gradient,value)=(_ELASTIC_REFERENCE_EGH(D,R,K) if reference
                                   else _ELASTIC_EGH(qloc,D,R,K,macro))
                energy+=float(value.sum())
                gl=gradient.detach().numpy();H=H.detach().numpy()
            else:
                energy+=float(energy_op(qloc,D,R,K,macro).sum())
                gl=grad_op(qloc,D,R,K,macro).detach().numpy()
            if not np.isfinite(gl).all():raise ValueError("nonfinite compatible residual")
            np.add.at(g,self.indices[b][self.mask[b]],gl[self.mask[b]])
            local_norm2+=float(np.sum(gl*gl))
            if hessian:
                if not fused:H=hess_op(qloc,D,R,K,macro).detach().numpy()
                if not np.isfinite(H).all() or np.linalg.norm(H-H.transpose(0,2,1))>1e-10*np.linalg.norm(H):
                    raise ValueError("unresolved compatible Hessian")
                if blocks is not None:
                    blocks.add(values,b,H)
                else:
                    ii=np.broadcast_to(self.indices[b,:,None],H.shape)
                    jj=np.broadcast_to(self.indices[b,None,:],H.shape)
                    valid=(ii>=0)&(jj>=0);m=int(np.count_nonzero(valid))
                    rr[cursor:cursor+m]=ii[valid];cc[cursor:cursor+m]=jj[valid];vv[cursor:cursor+m]=H[valid];cursor+=m
        relative=float(np.linalg.norm(g)/max(np.sqrt(local_norm2),1e-30))
        if not np.isfinite(energy) or energy<0 or not np.isfinite(local_norm2):
            raise ValueError("nonfinite compatible energy or residual")
        if not hessian:return energy,g,relative
        H=(blocks.finish(values) if blocks is not None else
           coo_matrix((vv[:cursor],(rr[:cursor],cc[:cursor])),shape=(self.n,self.n)).tocsr())
        H=((H+H.T)*.5).tocsr();H.sum_duplicates();H.eliminate_zeros();H.sort_indices()
        return energy,g,relative,H

    def evaluate(self,q,macro,hessian=False):
        if self._chunk_size is not None:
            return self._evaluate_batched(q,macro,hessian)
        l=self.local(q)
        energy=float(self._energy(l,self.DT,self.RT,self.KT,macro).sum())
        gl=self._grad(l,self.DT,self.RT,self.KT,macro).detach().numpy()
        g=np.zeros(self.n);np.add.at(g,self.indices[self.mask],gl[self.mask])
        relative=float(np.linalg.norm(g)/max(np.linalg.norm(gl),1e-30))
        if not np.isfinite(energy) or energy<0 or not np.isfinite(gl).all():
            raise ValueError("nonfinite compatible energy or residual")
        if not hessian:return energy,g,relative
        H=self._hess(l,self.DT,self.RT,self.KT,macro).detach().numpy()
        if not np.isfinite(H).all() or np.linalg.norm(H-H.transpose(0,2,1))>1e-10*np.linalg.norm(H):
            raise ValueError("unresolved compatible Hessian")
        ii=np.broadcast_to(self.indices[:,:,None],H.shape)
        jj=np.broadcast_to(self.indices[:,None,:],H.shape);valid=(ii>=0)&(jj>=0)
        H=coo_matrix((H[valid],(ii[valid],jj[valid])),shape=(self.n,self.n)).tocsr()
        H=((H+H.T)*.5).tocsr();H.sum_duplicates();H.eliminate_zeros();H.sort_indices()
        return energy,g,relative,H

    def _amg_modes(self,D):
        return np.eye(6)[np.arange(3,self.n+3)%6]/D[:,None]

    def _newton_direction(self,H,g):
        diagonal=np.abs(H.diagonal())
        if np.any(diagonal<=0) or not np.isfinite(diagonal).all():
            raise ValueError("unresolved compatible diagonal scaling")
        D=1/np.sqrt(diagonal);Dh=diags(D)
        if not self._iterative:
            lu=splu((Dh@H@Dh).tocsc(),permc_spec="MMD_AT_PLUS_A")
            if lu.L.nnz+lu.U.nnz>2_000_000:raise ValueError("compatible factor fill budget")
            return -D*lu.solve(D*g)
        A=(Dh@H@Dh).tocsr();b=D*g
        if np.any(A.diagonal()<=0):raise ValueError("positive diagonal needed for iterative compatible solve")
        # CG is used in the intended locally coercive regime. A successful
        # linear solve is not a positive-definiteness or stability certificate.
        # A preconditioner is only a numerical aid. Even if reused, each
        # changed Hessian receives its own converged linear residual check.
        import pyamg
        import inspect
        from time import perf_counter
        relkw="rtol" if "rtol" in inspect.signature(cg).parameters else "tol"
        for attempt in range(2):
            start=perf_counter()
            rebuilt=self._preconditioner is None or attempt==1
            if rebuilt:
                # Constant translation/rotation candidates mapped to the
                # scaled coordinates; anchor translations omitted.
                modes=self._amg_modes(D)
                ml=pyamg.smoothed_aggregation_solver(A,B=modes,symmetry="symmetric",max_coarse=120)
                complexity=ml.operator_complexity()
                if complexity>5 and self._uses_compatible_block_coordinates() and not self._uses_periodic_block_coordinates():
                    del ml
                    from ._ge_trust_region import _finite_spatial_aggregation
                    agg=_finite_spatial_aggregation(self,A,28_000_000)
                    ml=pyamg.smoothed_aggregation_solver(A,B=modes,symmetry="symmetric",max_coarse=120,aggregate=[('predefined',{'AggOp':agg}),'standard'],smooth=('jacobi',{'weighting':'local'}))
                    complexity=ml.operator_complexity()
                    entries=sum(v.nnz for lev in ml.levels for v in (getattr(lev,name,None) for name in ("A","P","R")) if v is not None)
                    if entries>28_000_000:raise ValueError("finite spatial hierarchy exceeds resource limit")
                if not np.isfinite(complexity) or complexity>5:raise ValueError("compatible AMG fill budget")
                # Preserve the existing admission path through 100k segments.
                # The newly qualified larger line-search domain also has an
                # absolute hierarchy bound, as does the trust-region solver.
                if len(self.pairs)>_LINE_SEARCH_EXTENDED_SEGMENT_THRESHOLD:
                    entries=sum(v.nnz for lev in ml.levels for v in
                                (getattr(lev,name,None) for name in ("A","P","R"))
                                if v is not None)
                    if not np.isfinite(complexity) or complexity<1 or entries>28_000_000:
                        raise ValueError("compatible line-search hierarchy exceeds resource limit")
                self._preconditioner=ml.aspreconditioner(cycle="V")
            count=[0]
            x,info=cg(A,b,M=self._preconditioner,atol=0.,maxiter=1500,
                callback=lambda _:count.__setitem__(0,count[0]+1),**{relkw:1e-10})
            err=float(np.linalg.norm(A@x-b)/max(np.linalg.norm(b),1e-30))
            dx=-D*x
            physical=float(np.linalg.norm(H@dx+g)/max(np.linalg.norm(g),1e-30))
            self._iterative_diagnostics.append(dict(iterations=count[0],rebuilt=rebuilt,residual=err,physical_residual=physical,seconds=perf_counter()-start,nnz=A.nnz,info=int(info)))
            if info==0 and np.isfinite(dx).all() and err<=1e-8 and physical<=1e-7 and float(dx@g)<0:
                return dx
        raise ValueError("iterative compatible equilibrium direction unresolved")

    def equilibrium(self,q,macro):
        if self._globalization=="trust-region":
            from ._ge_trust_region import equilibrium
            return equilibrium(self,q,macro,_tensor,_MAX_ROTATION)
        q=q.copy()
        for _ in range(_MAX_ITERATIONS):
            en,g,rel,H=self.evaluate(q,macro,True)
            if rel<1e-9:break
            dx=self._newton_direction(H,g)
            slope=float(dx@g)
            if not np.isfinite(dx).all() or slope>=0:
                raise ValueError("no resolved compatible energy descent direction")
            for i in range(18):
                f=2.**-i;trial=q+f*dx
                if np.max(np.linalg.norm(self.q_full(trial)[:,3:],axis=1))>=_MAX_ROTATION:continue
                en2,g2,rel2=self.evaluate(trial,macro)
                if (en2<=en+1e-4*f*slope+2e-15*max(abs(en),1e-30)
                    or (abs(en2-en)<=1e-13*max(abs(en),1e-30) and rel2<.8*rel)):
                    q=trial;break
            else:raise ValueError("compatible line search did not resolve")
        else:raise ValueError("compatible Newton iteration limit")
        stress,gfull,force,moment,physical_rel=self._physical_equilibrium_diagnostics(q,macro)
        return q,en,stress,gfull,force,moment,physical_rel

    def _physical_equilibrium_diagnostics(self,q,macro):
        """Check force and spatial moment balance of an existing state."""
        # Independent endpoint and conjugate-force checks of the solved state.
        l=self.local(q);gl=self._local_gradient(l,macro).reshape(-1,2,6)
        # The optimizer rotates in an absolute rotation-vector chart.
        # Convert chart derivatives to spatial moments before reporting
        # force/moment balance, using g_w = J_left(w).T @ moment.
        # All incidences of a compatible welded station have the same
        # absolute rotation chart. Evaluate the original scalar Jacobian
        # once per station, then gather in the original endpoint order.
        station_rot=self.q_full(q)[:,3:]
        station_jac=np.array([left_jacobian(w).T for w in station_rot])
        jac=station_jac[self.owner[self.pairs]].reshape(-1,3,3)
        gl=gl.copy()
        gl[:,:,3:]=np.linalg.solve(jac,gl[:,:,3:].reshape(-1,3,1)).reshape(-1,2,3)
        gfull=np.zeros((self.groups,6))
        np.add.at(gfull,self.owner[self.pairs].ravel(),gl.reshape(-1,6))
        fden=max(np.linalg.norm(gl[:,:,:3]),1e-30);mden=max(np.linalg.norm(gl[:,:,3:]),1e-30)
        anchor=float(np.linalg.norm(gfull[0,:3])/fden)
        gfull[0,:3]=0
        force=float(np.linalg.norm(gfull[:,:3])/fden);moment=float(np.linalg.norm(gfull[:,3:])/mden)
        if max(anchor,force,moment)>1e-6:raise ValueError("compatible force or moment not resolved")
        S=self._local_macro_gradient(l,macro)
        stress=np.einsum("aij,ij->a",VOIGT,S)*self.energy_ref/self.volume
        if not np.isfinite(stress).all():raise ValueError("unresolved compatible stress")
        physical_rel=float(np.linalg.norm(gfull)/max(np.linalg.norm(gl),1e-30))
        return stress,gfull,force,moment,physical_rel

    def geometry(self,q,macro):
        local=self.q_full(q)[self.owner]
        P=self.refp@(np.eye(3)+macro).T+local[:,:3]
        R=Rotation.from_rotvec(local[:,3:]).as_matrix()@self.refR
        return P,R

    def path_errors(self,q,macro):
        P,R=self.geometry(q,macro)
        pcur=self.p@(np.eye(3)+macro).T+self.q_full(q)[:len(self.p),:3]*self.ls
        Ccur=(np.eye(3)+macro)@self.C
        left=pcur[self.e[:,0]];right=pcur[self.e[:,1]]+self.sh@Ccur.T
        actual_l=P[self.start]*self.ls;actual_r=P[self.end]*self.ls
        errors=np.maximum(np.linalg.norm(actual_l-left,axis=1),np.linalg.norm(actual_r-right,axis=1))
        edge_error=np.linalg.norm((actual_r-actual_l)-(right-left),axis=1)
        endpoint=float(np.max(np.maximum(errors,edge_error)/self.L))
        physical_rotations=R@self.refR.transpose(0,2,1)
        rotation=float(np.max(np.linalg.norm(physical_rotations-physical_rotations[self.representatives],axis=(1,2))))
        gap=float(np.max(errors))
        if not np.isfinite([endpoint,rotation,gap]).all() or endpoint>1e-7 or rotation>1e-8:
            raise ValueError("compatible periodic constraints not resolved")
        return endpoint,rotation,gap

    def _recover_batched_geometry(self,P,current,pcur,Ccur):
        """Vectorized recovery from already evaluated physical screw strains."""
        n=len(self.edge_ids);pos=P*self.ls
        a,b=self.pairs.T
        if self._variable_segments:
            offsets=self._segment_offsets
            initial=np.linalg.norm(self.refp[b]-self.refp[a],axis=1)*self.ls
            arc=np.linalg.norm(current[:,:3],axis=1)*self.ls
            chord=np.linalg.norm(pos[b]-pos[a],axis=1)
            left=pcur[self.e[:,0]];right=pcur[self.e[:,1]]+self.sh@Ccur.T
            first=pos[self.start];last=pos[self.end]
            errors=np.maximum(np.linalg.norm(first-left,axis=1),np.linalg.norm(last-right,axis=1))
            endpoints=np.maximum(errors,np.linalg.norm((last-first)-(right-left),axis=1))/self.L
            estimate=np.linalg.norm(self.represented-self.data.exact_deltas,axis=1)
            arc_error=abs(np.add.reduceat(initial,offsets[:-1])-self.L)/self.L
            if (not all(np.isfinite(v).all() for v in (arc,initial,chord,estimate,arc_error,endpoints,errors))
                    or np.any(arc_error>1e-8) or np.any(arc<=0) or np.any(initial<=0)
                    or np.any(arc<chord-np.repeat(1e-10*self.L,self._segment_counts))):
                raise ValueError("unresolved compatible ragged edge geometry")
            return {eid:(pos[chain],initial[offsets[k]:offsets[k+1]].copy(),
                         arc[offsets[k]:offsets[k+1]].copy(),float(estimate[k]),float(arc_error[k]))
                    for k,(eid,chain) in enumerate(zip(self.edge_ids,self.chains))},float(np.max(endpoints)),float(np.max(errors))
        initial=(np.linalg.norm(self.refp[b]-self.refp[a],axis=1)*self.ls).reshape(n,self.sub)
        arc=(np.linalg.norm(current[:,:3],axis=1)*self.ls).reshape(n,self.sub)
        chord=np.linalg.norm(pos[b]-pos[a],axis=1).reshape(n,self.sub)
        left=pcur[self.e[:,0]];right=pcur[self.e[:,1]]+self.sh@Ccur.T
        first=pos[self.start];last=pos[self.end]
        errors=np.maximum(np.linalg.norm(first-left,axis=1),np.linalg.norm(last-right,axis=1))
        endpoints=np.maximum(errors,np.linalg.norm((last-first)-(right-left),axis=1))/self.L
        estimate=np.linalg.norm(self.represented-self.data.exact_deltas,axis=1)
        arc_error=abs(initial.sum(axis=1)-self.L)/self.L
        if (not all(np.isfinite(v).all() for v in (arc,initial,chord,estimate,arc_error,endpoints,errors)) or np.any(arc_error>1e-8)
            or np.any(arc<=0) or np.any(initial<=0) or np.any(arc<chord-1e-10*self.L[:,None])):
            raise ValueError("unresolved compatible edge geometry")
        return {eid:(pos[chain],initial[k].copy(),arc[k].copy(),float(estimate[k]),float(arc_error[k]))
                for k,(eid,chain) in enumerate(zip(self.edge_ids,self.chains))},float(np.max(endpoints)),float(np.max(errors))

    def _checkpoint_fingerprint(self):
        """Bind journal to exact prepared SI mechanics and implementation."""
        import hashlib
        from pathlib import Path
        import sys
        import scipy
        import pyamg
        hasher = hashlib.sha256()
        for value in (self.refp, self.refR, self.K, self.owner, self.pairs,
                      self.eps, self.C, self.sh, self.e, self.L, self.data.exact_deltas):
            array = np.ascontiguousarray(value)
            hasher.update(str(array.shape).encode())
            hasher.update(array.dtype.str.encode())
            hasher.update(memoryview(array).cast("B"))
        for ids in (self.data.node_ids, self.edge_ids):
            hasher.update(str(len(ids)).encode() + b":")
            for identity in ids:
                hasher.update(str(int(identity)).encode() + b";")
        for name in ("_compatible_periodic_geometrically_exact.py", "_ge_trust_region.py",
                     "_ge_periodic_reference.py", "_ge_periodic_input.py", "_ge_frame_common.py",
                     "_periodic_frame.py", "sections.py", "_ge_checkpoint_partition.py",
                     "_ge_checkpoint_journal.py", "_geometric_reference.py", "_ge_compatible_tangent.py",
                     "_ge_periodic_tangent.py", "geometrically_exact.py"):
            hasher.update(name.encode() + b":")
            hasher.update((Path(__file__).parent / name).read_bytes())
        options = (self.steps, self._globalization, self.shear_formulation, self.n,
                   self.ls, self.energy_ref, self.volume, self.data.root_id,
                   self._chunk_size, self._iterative,
                   sys.version, np.__version__, scipy.__version__, torch.__version__, pyamg.__version__)
        hasher.update(repr(options).encode())
        return hasher.hexdigest()

    def _solve_adaptive_equilibrium_path(self,q,M,path,journal=None):
        """Bounded proportional continuation; reject unsettled equilibrium or work."""
        previous=q.copy();last_t=0.;previous_energy=0.
        pending=[(i/self.steps,0) for i in range(1,self.steps+1)]
        # Failed trials may not commit physical state or quadrature work.
        refinements=0;endpoint_error,rotation_error,gap=self.path_errors(q,np.zeros((3,3)))
        if journal is not None:
            pending = journal.pending
            refinements = journal.record["refinements"]
            self._trust_negative_trials = journal.record["negative"]
            self._trust_rejected_trials = journal.record["rejected"]
            # Stream every accepted state through the original equilibrium,
            # work and geometry gates, keeping only the last two states in RAM.
            for index, record in enumerate(journal.accepted):
                t = record["fraction"]
                trial = journal.load(index)
                macro = _tensor(t*M)
                if np.max(np.linalg.norm(self.q_full(trial)[:,3:],axis=1)) >= _MAX_ROTATION:
                    raise ValueError("checkpoint rotation outside compatible chart")
                en, _, rrel = self.evaluate(trial, macro)
                stress, g, force, moment, rel = self._physical_equilibrium_diagnostics(trial, macro)
                value = float(stress @ self.eps) * self.volume
                next_energy = en * self.energy_ref
                local_work = .5 * (path[-1][1] + value) * (t-last_t)
                delta_energy = next_energy-previous_energy
                local_error = abs(local_work-delta_energy)/max(abs(local_work),abs(delta_energy),1e-30)
                if (not np.isfinite([rrel, local_error, next_energy, value]).all()
                        or rrel >= 1e-9 or local_error > 2e-3
                        or abs(value-record["work"]) > 1e-8*max(abs(value),1e-30)
                        or abs(next_energy-record["energy"]) > 1e-8*max(abs(next_energy),1e-30)):
                    raise ValueError("checkpoint equilibrium or local work replay mismatch")
                previous=q;q=trial;last_t=t;previous_energy=next_energy
                path.append((t,value))
                e,r,z=self.path_errors(q,t*M)
                endpoint_error=max(endpoint_error,e);rotation_error=max(rotation_error,r);gap=max(gap,z)
            logging.getLogger(__name__).info("verified checkpoint replay at load fraction %.6g, %d states",last_t,len(path)-1)
        recoverable={"trust equilibrium iteration limit","trust acceptance exhausted",
                     "trust radius exhausted","trust adaptive stagnation",
                     "compatible work quadrature increment"}
        while pending:
            t,depth=pending.pop(0);macro=_tensor(t*M);initial=q
            if len(path)>1:
                ratio=(t-last_t)/(last_t-path[-2][0])
                if 0<ratio<=2:
                    prediction=q+ratio*(q-previous)
                    if np.isfinite(prediction).all() and np.max(np.linalg.norm(self.q_full(prediction)[:,3:],axis=1))<1.2:
                        try:old_e,_,old_r=self.evaluate(q,macro);p_e,_,p_r=self.evaluate(prediction,macro)
                        except ValueError:pass
                        else:
                            if p_e<=old_e and p_r<.5*old_r:initial=prediction
            try:
                trial,en,stress,g,force,moment,rel=self.equilibrium(initial,macro)
                value=float(stress@self.eps)*self.volume;next_energy=en*self.energy_ref
                local_work=.5*(path[-1][1]+value)*(t-last_t);delta_energy=next_energy-previous_energy
                local_error=abs(local_work-delta_energy)/max(abs(local_work),abs(delta_energy),1e-30)
                if not np.isfinite(local_error) or local_error>2e-3:
                    raise ValueError("compatible work quadrature increment")
            except ValueError as exc:
                if depth>=6 or refinements>=4*self.steps or str(exc) not in recoverable:raise
                mid=.5*(last_t+t)
                if not last_t<mid<t:raise
                refinements+=1;pending[:0]=[(mid,depth+1),(t,depth+1)]
                logging.getLogger(__name__).info("compatible adaptive split %.6g -> %.6g via %.6g (%s)",last_t,t,mid,exc)
                if journal is not None:
                    journal.save(pending, refinements, self._trust_negative_trials, self._trust_rejected_trials)
                continue
            previous=q.copy();q=trial;last_t=t;previous_energy=next_energy
            path.append((t,value))
            e,r,z=self.path_errors(q,t*M)
            endpoint_error=max(endpoint_error,e);rotation_error=max(rotation_error,r);gap=max(gap,z)
            logging.getLogger(__name__).info("compatible accepted load fraction %.6g, step %d, relative residual %.3g",t,len(path)-1,rel)
            if journal is not None:
                journal.save(pending, refinements, self._trust_negative_trials, self._trust_rejected_trials,
                             state=q, fraction=t, work=value, energy=next_energy)
        self._accepted_load_fractions=tuple(t for t,_ in path[1:])
        return q,en,stress,g,force,moment,rel,endpoint_error,rotation_error,gap

    def _solve_path(self):
        """Return the accepted proportional branch and independent work checks."""
        q=np.zeros(self.n)
        M=np.einsum("a,aij->ij",self.eps,VOIGT)
        path=[(0.,0.)]
        endpoint_error,rotation_error,gap=self.path_errors(q,np.zeros((3,3)))
        if self._adaptive_load:
            if self._checkpoint_dir is None:
                q,en,stress,g,force,moment,rel,endpoint_error,rotation_error,gap=self._solve_adaptive_equilibrium_path(q,M,path)
            else:
                from ._ge_checkpoint_journal import ContinuationJournal
                journal = ContinuationJournal(self._checkpoint_dir, self._checkpoint_fingerprint(),
                                              self.n, self.steps)
                with journal.open():
                    q,en,stress,g,force,moment,rel,endpoint_error,rotation_error,gap=self._solve_adaptive_equilibrium_path(q,M,path,journal)
        else:
            for i in range(1,self.steps+1):
                t=i/self.steps
                q,en,stress,g,force,moment,rel=self.equilibrium(q,_tensor(t*M))
                path.append((t,float(stress@self.eps)*self.volume))
                e,r,z=self.path_errors(q,t*M)
                endpoint_error=max(endpoint_error,e);rotation_error=max(rotation_error,r);gap=max(gap,z)
                logging.getLogger(__name__).info(
                    "compatible periodic equilibrium step %d/%d, relative residual %.3g",
                    i,self.steps,rel)
        work=sum(.5*(a[1]+b[1])*(b[0]-a[0]) for a,b in zip(path[:-1],path[1:]))
        energy=en*self.energy_ref
        if not np.isfinite([work,energy]).all() or energy<=0 or abs(work/energy-1)>5e-3:
            raise ValueError("compatible work not resolved at requested step size")
        P,R=self.geometry(q,M)
        rest=_xi(self.refp[self.pairs],self.refR[self.pairs])
        current=_xi(P[self.pairs],R[self.pairs])
        delta=current-rest
        manual=.5*np.sum(self.K*delta**2)*self.energy_ref
        if not np.isfinite(manual) or abs(manual/energy-1)>1e-8:raise ValueError("independent compatible screw energy mismatch")
        def frozen_energy(A):
            pos,rot=self.geometry(q,A)
            strain=_xi(pos[self.pairs],rot[self.pairs])-rest
            return .5*np.sum(self.K*strain**2)*self.energy_ref
        h=1e-6
        oracle=np.array([(frozen_energy(M+h*v)-frozen_energy(M-h*v))/(2*h*self.volume) for v in VOIGT])
        stress_err=float(np.linalg.norm(oracle-stress)/max(np.linalg.norm(stress),1e-30))
        if not np.isfinite(stress_err) or stress_err>1e-6:raise ValueError("compatible virtual work mismatch")
        return (q,M,energy,work,stress,g,force,moment,rel,stress_err,P,R,rest,current,
                endpoint_error,rotation_error,gap)

    def run(self,tangent_diagnostic):
        (q,M,energy,work,stress,g,force,moment,rel,stress_err,P,R,rest,current,
         endpoint_error,rotation_error,gap)=self._solve_path()
        # Recover lifted centerline geometry and continuous screw arcs.
        pcur=self.p@(np.eye(3)+M).T+self.q_full(q)[:len(self.p),:3]*self.ls
        Ccur=(np.eye(3)+M)@self.C
        if self._chunk_size is not None:
            edge_geometry,e,z=self._recover_batched_geometry(P,current,pcur,Ccur)
            endpoint_error=max(endpoint_error,e);gap=max(gap,z)
        else:
            edge_geometry={}
            for k,(eid,chain) in enumerate(zip(self.edge_ids,self.chains)):
                positions=P[chain]*self.ls
                arc=np.linalg.norm(_xi(P[np.stack((chain[:-1],chain[1:]),axis=1)],R[np.stack((chain[:-1],chain[1:]),axis=1)])[:,:3],axis=1)*self.ls
                initial=np.linalg.norm(np.diff(self.refp[chain],axis=0),axis=1)*self.ls
                chord=np.linalg.norm(np.diff(positions,axis=0),axis=1)
                left=pcur[self.e[k,0]];right=pcur[self.e[k,1]]+Ccur@self.sh[k]
                gap=max(gap,float(np.linalg.norm(positions[0]-left)),float(np.linalg.norm(positions[-1]-right)))
                endpoint_error=max(endpoint_error,float(max(np.linalg.norm(positions[0]-left),np.linalg.norm(positions[-1]-right),
                      np.linalg.norm((positions[-1]-positions[0])-(right-left)))/self.L[k]))
                estimate=float(np.linalg.norm(self.represented[k]-self.data.exact_deltas[k]))
                arc_error=float(abs(initial.sum()-self.L[k])/self.L[k])
                if arc_error>1e-8 or np.any(arc<=0) or np.any(arc<chord-1e-10*self.L[k]) or not np.isfinite(arc).all():
                    raise ValueError("unresolved compatible edge geometry")
                edge_geometry[eid]=(positions,initial,arc,estimate,arc_error)
        if endpoint_error>1e-7:raise ValueError("compatible lifted endpoint mismatch")
        tangent=None
        if tangent_diagnostic:
            # Retain the exact same numerical two-step tangent contract as
            # the native provider, independently of AD's Newton Hessians.
            lens=np.linalg.norm(self.d,axis=1)
            tangent=condensed_tangent(P,R,self.refp,rest,self.pairs,lens,self.K*lens[:,None],
                                     dict(enumerate(self.owner)),self.groups,self.energy_ref,self.volume,VOIGT)
        modes=.5*self.K*(current-rest)**2*self.energy_ref
        if self._variable_segments:
            edge_strain_energy=_edge_energy_components(self.edge_ids,1,
                    np.add.reduceat(modes,self._segment_offsets[:-1],axis=0),energy)
        else:
            edge_strain_energy=_edge_energy_components(self.edge_ids,self.sub,modes,energy)
        origin=np.asarray([float(x) for x in self.data.exact_coordinates[self.data.root_id]])
        return dict(node_ids=tuple(self.ids),periodic_positions_relative_m=pcur,geometry_origin_m=origin,
                    reference_cell_m=self.C,deformed_cell_m=Ccur,macro_strain=self.eps,macro_stress_Pa=stress,
                    strain_energy_J=energy,prescribed_work_J=work,work_relative_error=abs(work/energy-1),
                    force_residual_N=float(np.linalg.norm(g[:,:3])*self.fs),
                    moment_residual_Nm=float(np.linalg.norm(g[:,3:])*self.energy_ref),
                    equilibrium_relative=rel,energy_stress_relative=stress_err,
                    maximum_edge_endpoint_relative_error=endpoint_error,
                    equilibrium_force_relative=force,equilibrium_moment_relative=moment,
                    maximum_periodic_gap_m=gap,maximum_periodic_rotation_error=rotation_error,
                    minimum_chart_margin=None,edge_geometry=edge_geometry,edge_strain_energy=edge_strain_energy,tangent_result=tangent,
                    maximum_compatible_rotation_rad=float(np.max(np.linalg.norm(self.q_full(q)[:,3:],axis=1))),
                    trust_region_trial_negative_curvature_count=self._trust_negative_trials,
                    trust_region_rejected_trials=self._trust_rejected_trials,
                    accepted_load_fractions=self._accepted_load_fractions)


# Bounded by actual full heterogeneous network equilibrium evidence, not
# the much larger broad-phase candidate search domain.
_LARGE_COMPATIBLE_MAX_SEGMENTS=165000
_LINE_SEARCH_EXTENDED_SEGMENT_THRESHOLD=100000
_LARGE_COMPATIBLE_MAX_COORDINATES=180000
_LARGE_TRUST_MAX_COORDINATES=560000

def _prepare_compatible_data(graph,cell,image_shift,*,length_unit,macro_strain,material_override,
                             section_override,subdivisions,load_steps,tangent_diagnostic,max_coordinates):
    from ._ge_periodic_input import prepare_compatible_data
    return prepare_compatible_data(graph,cell,image_shift,length_unit=length_unit,macro_strain=macro_strain,
        material_override=material_override,section_override=section_override,subdivisions=subdivisions,
        load_steps=load_steps,tangent_diagnostic=tangent_diagnostic,
        max_segments=_LARGE_COMPATIBLE_MAX_SEGMENTS,max_coordinates=max_coordinates)

def solve(graph,cell,image_shift,*,length_unit,macro_strain,material_override=None,
          section_override=None,subdivisions=4,load_steps=24,tangent_diagnostic=False,shear_formulation="screw",globalization="line-search",adaptive_load=False,checkpoint_dir=None):
    if checkpoint_dir is not None and not adaptive_load:
        raise ValueError("checkpoint requires adaptive compatible equilibrium")
    if type(globalization) is not str or globalization not in ("line-search","trust-region"):
        raise ValueError("unknown compatible globalization")
    if type(adaptive_load) is not bool or (adaptive_load and globalization!="trust-region"):
        raise ValueError("adaptive load requires compatible trust-region equilibrium")
    max_coordinates=(_LARGE_TRUST_MAX_COORDINATES if globalization=="trust-region"
                     else _LARGE_COMPATIBLE_MAX_COORDINATES)
    counts=None
    if isinstance(subdivisions,Mapping):
        if not isinstance(graph,StructureGraph) or graph.dimension!=3:
            raise TypeError("expected 3D StructureGraph")
        edge_count=len(graph.edges)
        if not 1<=edge_count<=_LARGE_COMPATIBLE_MAX_SEGMENTS:
            raise ValueError("large compatible frame exceeds tested segment/coordinate bounds")
        if len(subdivisions)!=edge_count:
            raise ValueError("subdivisions mapping requires exactly the stable original edge IDs")
        # Detach an explicitly bounded, complete mapping. A custom Mapping
        # may yield repeated keys even when its reported length is correct.
        values={}
        for k,v in subdivisions.items():
            if (len(values)>=edge_count or not isinstance(k,Integral)
                    or isinstance(k,(bool,np.bool_)) or k not in graph.edges or k in values):
                raise ValueError("subdivisions mapping requires exactly the stable original edge IDs")
            if not isinstance(v,Integral) or isinstance(v,(bool,np.bool_)) or not 1<=v<=8:
                raise ValueError("subdivisions mapping values must be integers from 1 to 8")
            values[int(k)]=int(v)
        if len(values)!=edge_count:
            raise ValueError("subdivisions mapping requires exactly the stable original edge IDs")
        subdivisions=values
        # Validate requested discrete size before building any native stations.
        segments=sum(map(int,subdivisions.values()));edges=len(graph.edges)
        coords=6*(len(graph.nodes)+segments-edges)-3
        if segments>_LARGE_COMPATIBLE_MAX_SEGMENTS or coords>max_coordinates:
            raise ValueError("large compatible frame exceeds tested segment/coordinate bounds")
        large=edges>_MAX_FRAME_EDGES or segments>_MAX_NATIVE_SEGMENTS or coords>6150
        if large and tangent_diagnostic:
            raise ValueError("large compatible equilibrium does not support condensed tangent diagnostic")
        data=prepare(graph,cell,image_shift,length_unit=length_unit,macro_strain=macro_strain,
                    material_override=material_override,section_override=section_override,
                    subdivisions=1,load_steps=load_steps,
                    _size_limits=(_LARGE_COMPATIBLE_MAX_SEGMENTS,_LARGE_COMPATIBLE_MAX_SEGMENTS) if large else None)
        counts=np.array([subdivisions[k] for k in data.edge_ids],dtype=np.int32)
    else:
        data,large=_prepare_compatible_data(graph,cell,image_shift,length_unit=length_unit,macro_strain=macro_strain,
            material_override=material_override,section_override=section_override,subdivisions=subdivisions,
            load_steps=load_steps,tangent_diagnostic=tangent_diagnostic,max_coordinates=max_coordinates)
    if globalization=="trust-region":
        try:import pyamg
        except ModuleNotFoundError as exc:
            if exc.name!="pyamg":raise
            raise ImportError("Compatible trust-region equilibrium requires the solid-iterative extra.") from exc
    if checkpoint_dir is not None and not np.any(data.strain):
        raise ValueError("checkpoint requires nonzero proportional load")
    if not large:
        return reference_result(data,tangent_diagnostic,shear_formulation=shear_formulation,_segment_counts=counts) if not np.any(data.strain) else _Cell(data,shear_formulation=shear_formulation,globalization=globalization,_segment_counts=counts,adaptive_load=adaptive_load,checkpoint_dir=checkpoint_dir).run(tangent_diagnostic)
    if not np.any(data.strain):
        return reference_result(data,False,max_coordinates=max_coordinates,shear_formulation=shear_formulation,_segment_counts=counts)
    try:
        import pyamg
    except ModuleNotFoundError as exc:
        if exc.name!="pyamg":raise
        raise ImportError("Large compatible equilibrium requires the FiberNet solid-iterative extra.") from exc
    return _Cell(data,chunk_size=1024,iterative=True,max_coordinates=max_coordinates,shear_formulation=shear_formulation,globalization=globalization,_segment_counts=counts,adaptive_load=adaptive_load,checkpoint_dir=checkpoint_dir).run(False)
