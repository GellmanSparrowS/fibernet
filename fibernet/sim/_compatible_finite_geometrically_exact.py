# SPDX-License-Identifier: MIT
"""Bounded straight finite welded-frame equilibrium in shared compatible coordinates."""
from collections.abc import Mapping
from fractions import Fraction
import logging
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np

from fibernet.core.structure_graph import StructureGraph, _reject_masked_coordinates
from fibernet.core.material import Material
from fibernet.sim.nodal_controls import prepare_nodal_controls
from fibernet.units import LENGTH_FACTORS
from ._compatible_periodic_geometrically_exact import (
    _Cell, _tensor, _MAX_ROTATION, _MAX_ITERATIONS,
)
from ._ge_compatible_tangent import _xi
from ._geometric_reference import left_jacobian
from ._periodic_frame import _prepare_periodic_frame_members
from .sections import _resolve_rectangular_sections

# Separate tested finite resource envelope from the periodic backend.
_FINITE_COMPATIBLE_MAX_SEGMENTS=46000
_FINITE_COMPATIBLE_MAX_COORDINATES=83000
_FINITE_TRUST_MAX_COORDINATES=160000
_FINITE_CHECKPOINT_MAX_COORDINATES=330000
_FINITE_CHECKPOINT_MAX_SEGMENTS=90000
_MIB=1024**2


def _prepare(graph, length_unit, material_override, section_override, sub, steps, ctrl, *,
             max_segments=_FINITE_COMPATIBLE_MAX_SEGMENTS,max_coordinates=_FINITE_COMPATIBLE_MAX_COORDINATES):
    # The existing member validator works for both lifted and ordinary edges.
    # Every finite shift is identically zero; no artificial periodic constraint.
    if not isinstance(graph, StructureGraph) or graph.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not isinstance(length_unit, str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit length_unit required")
    if type(sub) is not int or not 1 <= sub <= 8 or type(steps) is not int or not 4 <= steps <= 120:
        raise ValueError("unsupported subdivisions or load steps")
    count = len(graph.edges)
    if not 1 <= count*sub <= max_segments or len(graph.nodes) > 2*count:
        raise ValueError("bounded compatible finite frame size")
    if 6*(len(graph.nodes)+count*(sub-1)) > max_coordinates:
        raise ValueError("compatible finite coordinate budget")
    rectangles = _resolve_rectangular_sections(graph, section_override)
    if isinstance(material_override,Mapping):
        detached = {}
        for k,v in material_override.items():
            if (not isinstance(k,Integral) or isinstance(k,(bool,np.bool_)) or k not in graph.edges
                    or k in detached or not isinstance(v,Material)):
                raise ValueError("material override needs unique known edge IDs and Material values")
            detached[int(k)] = v
        material_override = detached
    fac = Fraction(float(LENGTH_FACTORS[length_unit]))
    # Characteristic scale for the shared member length-ratio admission.
    xyz0 = np.array([graph.nodes[k].position for k in ctrl.node_ids], dtype=float)
    h = float(np.max(np.ptp(xyz0, axis=0)))*float(fac)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("unresolved finite frame extent")
    ids, rows, xyz, inc, prepared, resolved, _ = _prepare_periodic_frame_members(
        graph, {}, material_override, [[Fraction(0)]*3 for _ in range(3)], fac, h,
        rectangular_sections=rectangles,
    )
    fixed = {ctrl.node_ids[i] for i in ctrl.fixed_rows}
    seen = set()
    components = []
    for root in ids:
        if root in seen:
            continue
        group = {root}
        stack = [root]
        while stack:
            for nxt, _ in inc[stack.pop()]:
                if nxt not in group:
                    group.add(nxt)
                    stack.append(nxt)
        if len(group) < 2 or not group & fixed:
            raise ValueError("each finite component needs a fully clamped node")
        seen.update(group)
        components.append(np.array([rows[k] for k in sorted(group)], dtype=int))
    root = ids[0]
    origin = np.array([float(v) for v in xyz[root]])
    p = np.array([[float(a-b) for a,b in zip(xyz[k],xyz[root])] for k in ids])
    edge_ids = [k for *_,k in prepared]
    e = np.array([(rows[i], rows[j]) for i,j,*_ in prepared], dtype=int)
    exact = np.array([d for i,j,d,s,k in prepared])
    L = np.linalg.norm(exact, axis=1)
    d = p[e[:,1]]-p[e[:,0]]
    if (not np.isfinite(origin).all() or not np.isfinite(p).all()
            or np.max(np.linalg.norm(d-exact, axis=1)/L) > 1e-9):
        raise ValueError("unresolved represented edge geometry")
    densities = [resolved[k][1].density for k in edge_ids]
    if not all(isinstance(v,Real) and not isinstance(v,(bool,np.bool_)) and np.isfinite(v) and .1<=v<=1e6 for v in densities):
        raise ValueError("unsupported density")
    return SimpleNamespace(
        subdivisions=sub, load_steps=steps, strain=np.zeros(6), cell=np.zeros((3,3)),
        volume=0., rectangles=rectangles, node_ids=ids, edge_ids=edge_ids,
        edge_rows=e, shifts=np.zeros((len(e),3),dtype=int), positions=p,
        exact_deltas=exact, lengths=L, represented_deltas=d,
        properties=[s for i,j,d,s,k in prepared],
        origin=origin, components=components,
    )


def _large_affine_boundary(data,bound,target,ls):
    """Admit only resolved small-gradient affine prescribed controls.

    A macroscopic displacement scales with specimen size, not fiber length.
    Keep the original local-control cap for every other case; the extended
    checkpoint route additionally checks accepted local screw strains.
    """
    if np.max(np.linalg.norm(target[:,:3],axis=1))>1.0:return False
    for rows in data.components:
        if np.max(np.linalg.norm(target[rows,:3],axis=1))<=.15:continue
        controlled=rows[np.all(bound[rows,:3],axis=1)]
        if len(controlled)<4:return False
        p=data.positions[controlled];h=float(np.max(np.ptp(p,axis=0)))
        if not np.isfinite(h) or h<=0:return False
        x=(p-p.mean(0))/h;u=target[controlled,:3]*ls/h;u0=u.mean(0);y=u-u0
        C,_,rank,sv=np.linalg.lstsq(x,y,rcond=None)
        if rank!=3 or sv[-1]<=1e-6*sv[0] or np.linalg.norm(C,ord=2)>.05:return False
        error=np.max(np.linalg.norm(x@C-y,axis=1))
        if error>1e-10*max(np.max(np.linalg.norm(u,axis=1)),1e-15):return False
    return True


class _FiniteCell(_Cell):
    """Use the same local potential and sparse free-coordinate assembly."""
    def __init__(self, data, ctrl, prescribed, rotation_fixed, shear_formulation, globalization="line-search",
                 _segment_counts=None,max_coordinates=_FINITE_COMPATIBLE_MAX_COORDINATES):
        segments=len(data.edge_ids)*data.subdivisions if _segment_counts is None else int(np.sum(_segment_counts,dtype=np.int64))
        # For modest welded pose counts, even the dense triangular LU
        # worst-case n*(n+1) remains below the existing two-million-entry
        # direct factor guard. Avoid an unnecessary AMG hierarchy when many
        # short members connect a small number of welded stations.
        total_coordinates=6*(len(data.node_ids)+segments-len(data.edge_ids))
        iterative=(len(data.edge_ids)>160 or segments>1024) and total_coordinates>1400
        super().__init__(data, chunk_size=512,
                         iterative=iterative,
                         max_coordinates=max_coordinates,
                         shear_formulation=shear_formulation,globalization=globalization,_segment_counts=_segment_counts)
        fixed = {ctrl.node_ids[i] for i in ctrl.fixed_rows}
        row = {k:i for i,k in enumerate(ctrl.node_ids)}
        self.bound = np.zeros((self.groups,6), dtype=bool)
        self.target = np.zeros((self.groups,6))
        self.loads = np.zeros((self.groups,6))
        for k,nid in enumerate(self.ids):
            if nid in fixed:
                self.bound[k] = True
            elif nid in prescribed:
                self.bound[k,:3] = True
                self.bound[k,3:] = nid in rotation_fixed
                self.target[k,:3] = prescribed[nid]/self.ls
            actual_force = np.asarray(ctrl.forces[row[nid]])
            self.loads[k,:3] = actual_force/self.fs
            if np.any((actual_force!=0)&(self.loads[k,:3]==0)):
                raise ValueError("unresolved normalized force")
            if nid in prescribed and np.any((prescribed[nid]!=0)&(self.target[k,:3]==0)):
                raise ValueError("unresolved normalized displacement")
        if (not np.isfinite(self.target).all() or not np.isfinite(self.loads).all()
                or np.any(np.abs(self.loads[:,:3])>1e4)):
            raise ValueError("bounded compatible finite controls")
        self._extended_affine_boundary=bool(np.any(np.linalg.norm(self.target[:,:3],axis=1)>.15))
        if self._extended_affine_boundary and (globalization!="trust-region" or max_coordinates!=_FINITE_CHECKPOINT_MAX_COORDINATES
                or np.any(self.loads) or not _large_affine_boundary(data,self.bound,self.target,self.ls)):
            raise ValueError("bounded compatible finite controls")
        self.free = ~self.bound
        self.n = int(self.free.sum())
        ind = np.full(self.bound.shape,-1,dtype=int)
        ind[self.free] = np.arange(self.n)
        self.indices = ind[self.owner[self.pairs]].reshape(-1,12)
        self.mask = self.indices>=0
        self.force = self.loads[self.free]
        if self._iterative:
            try:
                import pyamg
            except ModuleNotFoundError as exc:
                if exc.name!="pyamg":
                    raise
                raise ImportError("Large compatible equilibrium requires the FiberNet solid-iterative extra.") from exc
        self.t = 0.
        self.zero = _tensor(np.zeros((3,3)))
        self.has_prescribed = bool(prescribed)
        self.has_force = bool(np.any(self.loads[:,:3]))
        self.rows = row
        self.ctrl = ctrl
        # Exact reference rigid translations and infinitesimal rigid rotations
        # restricted to the actual free coordinate slots. Used only by AMG.
        gp = np.empty((self.groups,3))
        gp[self.owner] = self.refp
        gp -= gp.mean(axis=0)
        B = np.zeros((self.groups,6,6))
        B[:,:3,:3] = np.eye(3)
        B[:,3:,3:] = np.eye(3)
        B[:,:3,3:] = np.cross(np.eye(3)[None,:,:],gp[:,None,:]).transpose(0,2,1)
        self.rigid = B[self.free]
        # Drop linearly dependent candidates (e.g. isolated rotational slots).
        if self.n:
            U,s,_ = np.linalg.svd(self.rigid,full_matrices=False)
            self.rigid = U[:,s>64*np.finfo(float).eps*s[0]]
            if not self.rigid.shape[1]:
                raise ValueError("no resolved restricted compatible AMG modes")

    def _uses_compatible_block_coordinates(self):
        return True

    def _amg_modes(self,D):
        return self.rigid/D[:,None]

    def q_full(self,q):
        full = self.t*self.target
        full[self.free] = q
        return full

    def _potential(self,q,hessian=False):
        values = self.evaluate(q,self.zero,hessian)
        en,g,rel = values[:3]
        # _Cell's relative internal residual denominator is the norm of all
        # local endpoint gradients. Include dead loads in the balance scale.
        gn = float(np.linalg.norm(g))
        den = gn/rel if rel>0 else gn
        residual = g-self.t*self.force
        potential = en-self.t*float(self.force@q)
        relative = float(np.linalg.norm(residual)/max(den,np.linalg.norm(self.t*self.force),1e-30))
        if not np.isfinite([potential,relative]).all():
            raise ValueError("nonfinite finite-frame potential")
        return (potential,residual,relative,*values[3:])

    def _balance(self,q):
        full = self.q_full(q)
        gl = self._local_gradient(self.local(q),self.zero).reshape(-1,2,6).copy()
        # Reuse the identical spatial-chart Jacobian of each welded station.
        station_jac = np.array([left_jacobian(w).T for w in full[:,3:]])
        jac = station_jac[self.owner[self.pairs]].reshape(-1,3,3)
        gl[:,:,3:] = np.linalg.solve(jac,gl[:,:,3:].reshape(-1,3,1)).reshape(-1,2,3)
        internal = np.zeros_like(full)
        np.add.at(internal,self.owner[self.pairs].ravel(),gl.reshape(-1,6))
        residual = internal-self.t*self.loads
        free_residual = np.where(self.free,residual,0.)
        fr = np.linalg.norm(free_residual[:,:3])/max(np.linalg.norm(gl[:,:,:3]),np.linalg.norm(self.t*self.loads[:,:3]),1e-30)
        mr = np.linalg.norm(free_residual[:,3:])/max(np.linalg.norm(gl[:,:,3:]),1e-30)
        if not np.isfinite([fr,mr]).all() or max(fr,mr)>1e-6:
            raise ValueError("finite compatible free force or moment unresolved")
        return np.where(self.bound,residual,0.)

    def _check_extended_boundary_state(self,current,rest):
        if not self._extended_affine_boundary:return
        delta=current-rest;length=np.linalg.norm(rest[:,:3],axis=1)
        if (np.any(length<=0) or np.max(np.linalg.norm(delta[:,:3],axis=1)/length)>.15
                or np.max(np.linalg.norm(delta[:,3:],axis=1))>.5):
            raise ValueError("extended affine boundary local screw strain outside admitted domain")

    def _finite_checkpoint_fingerprint(self):
        """Bind fixed-step state replay to the actual finite constraints and native source."""
        import hashlib,sys,scipy,torch,pyamg
        from pathlib import Path
        hasher=hashlib.sha256()
        for value in (self.refp,self.refR,self.K,self.owner,self.pairs,self.e,self.L,
                      self.data.exact_deltas,self.data.origin,self.bound,self.target,self.loads,self.indices):
            array=np.ascontiguousarray(value)
            hasher.update(str(array.shape).encode()+b":"+array.dtype.str.encode()+b":")
            hasher.update(memoryview(array).cast("B"))
        for ids in (self.data.node_ids,self.edge_ids,self.ctrl.node_ids):
            hasher.update(str(len(ids)).encode()+b":")
            for identity in ids:hasher.update(str(int(identity)).encode()+b";")
        for name in ("_compatible_finite_geometrically_exact.py","_compatible_periodic_geometrically_exact.py",
                     "_ge_trust_region.py","_ge_periodic_reference.py","_periodic_frame.py","sections.py",
                     "_ge_checkpoint_journal.py","_ge_checkpoint_partition.py","_ge_compatible_tangent.py",
                     "_geometric_reference.py","_ge_frame_common.py","nodal_controls.py","geometrically_exact.py"):
            hasher.update(name.encode()+b":")
            hasher.update((Path(__file__).parent/name).read_bytes())
        hasher.update(repr((self.steps,self._globalization,self.shear_formulation,self.n,self.ls,self.energy_ref,
                            self._chunk_size,self._iterative,sys.version,np.__version__,scipy.__version__,
                            torch.__version__,pyamg.__version__)).encode())
        return hasher.hexdigest()

    def run_finite(self,checkpoint_dir=None):
        if checkpoint_dir is None:return self._run_finite()
        if self._globalization!="trust-region" or not self.n or not (np.any(self.target) or np.any(self.force)):
            raise ValueError("finite checkpoint requires nonzero compatible trust-region solve")
        from ._ge_checkpoint_journal import ContinuationJournal
        journal=ContinuationJournal(checkpoint_dir,self._finite_checkpoint_fingerprint(),self.n,self.steps)
        with journal.open():
            return self._run_finite(journal)

    def _run_finite(self,journal=None):
        q = np.zeros(self.n)
        P0,R0 = self.geometry(q,np.zeros((3,3)))
        reference_screw=_xi(P0[self.pairs],R0[self.pairs]) if self._extended_affine_boundary else None
        work_p = work_f = 0.
        prior = np.zeros_like(self.target)
        prev_q = self.q_full(q)
        pt = 0.
        chart_margin = float(np.pi)
        if self.n and self._globalization=="trust-region":
            from ._ge_trust_region import _reference_preconditioner,_minimize
            # Reference tangent must be built before any imposed motion or
            # dead load, in the actual finite free coordinate space.
            self._trust_reference=_reference_preconditioner(self,_tensor)
        start=1
        if journal is not None:
            if journal.record["refinements"]!=0 or any(d!=0 for _,d in journal.pending):
                raise ValueError("fixed finite checkpoint cannot replay adaptive states")
            self._trust_negative_trials=journal.record["negative"]
            self._trust_rejected_trials=journal.record["rejected"]
            for index,rec in enumerate(journal.accepted):
                t=(index+1)/self.steps
                if rec["fraction"]!=t:raise ValueError("finite checkpoint load fraction mismatch")
                self.t=t;q=journal.load(index)
                if np.max(np.linalg.norm(self.q_full(q)[:,3:],axis=1))>=_MAX_ROTATION:
                    raise ValueError("finite checkpoint rotation outside compatible chart")
                en,g,relative=self._potential(q)
                if relative>=1e-9:raise ValueError("finite checkpoint equilibrium mismatch")
                reaction=self._balance(q)
                p1,r1=self.geometry(q,np.zeros((3,3)))
                screw=_xi(p1[self.pairs],r1[self.pairs])
                self._check_extended_boundary_state(screw,reference_screw)
                chart_margin=min(chart_margin,float(np.pi-np.max(np.linalg.norm(screw[:,3:],axis=1))))
                full=self.q_full(q)
                work_p+=.5*float(np.sum((prior[:,:3]+reaction[:,:3])*self.target[:,:3]))*(t-pt)*self.energy_ref
                work_f+=.5*(pt+t)*float(np.sum(self.loads[:,:3]*(full[:,:3]-prev_q[:,:3])))*self.energy_ref
                energy=float(self.evaluate(q,self.zero)[0])*self.energy_ref
                if (not np.isfinite([energy, work_p, work_f]).all() or energy<=0 or
                    abs(rec["energy"]-energy)>1e-8*max(energy,1e-30) or
                    abs(rec["work"]-work_p-work_f)>1e-8*max(abs(work_p)+abs(work_f),1e-30)):
                    raise ValueError("finite checkpoint physical work replay mismatch")
                prior,prev_q,pt=reaction,full,t
            start=len(journal.accepted)+1
            logging.getLogger(__name__).info("verified finite checkpoint replay %d/%d",start-1,self.steps)
        for i in range(start,self.steps+1):
            self.t = t = i/self.steps
            if self.n and self._globalization=="trust-region":
                def potential(x, macro, hessian=False):
                    return self._potential(x,hessian)
                q,_ = _minimize(self,q,self.zero,_tensor,_MAX_ROTATION,evaluate=potential)
            elif self.n:
                for _ in range(_MAX_ITERATIONS):
                    en,g,rel,H = self._potential(q,True)
                    if rel<1e-9:
                        break
                    dx = self._newton_direction(H,g)
                    slope = float(dx@g)
                    if not np.isfinite(dx).all() or slope>=0:
                        raise ValueError("no resolved finite compatible descent direction")
                    for j in range(18):
                        f = 2.**(-j)
                        trial = q+f*dx
                        if np.max(np.linalg.norm(self.q_full(trial)[:,3:],axis=1))>=_MAX_ROTATION:
                            continue
                        en2,g2,rel2 = self._potential(trial)
                        if (en2<=en+1e-4*f*slope+2e-15*max(abs(en),1e-30)
                            or (abs(en2-en)<=1e-13*max(abs(en),1e-30) and rel2<.8*rel)):
                            q=trial
                            break
                    else:
                        raise ValueError("finite compatible line search unresolved")
                else:
                    raise ValueError("finite compatible Newton iteration limit")
            try:
                reaction = self._balance(q)
            except ValueError:
                if self._globalization!="trust-region":
                    raise
                # A combined residual may hide a weak but unresolved
                # rotational mode. Refine with the actual tangent without
                # changing the separate force/moment acceptance tests.
                for _ in range(4):
                    en,g,rel,H=self._potential(q,True)
                    dx=self._newton_direction(H,g)
                    trial=q+dx
                    if np.max(np.linalg.norm(self.q_full(trial)[:,3:],axis=1))>=_MAX_ROTATION:
                        raise ValueError("finite trust polishing left rotation chart")
                    en2,_,rel2=self._potential(trial)
                    if en2>en+1e-13*max(abs(en),1e-30) or rel2>=1e-9:
                        raise ValueError("finite trust polishing unresolved")
                    q=trial
                    try:
                        reaction=self._balance(q)
                        break
                    except ValueError:
                        continue
                else:
                    raise ValueError("finite trust separate physical balance unresolved")
            accepted_p,accepted_R = self.geometry(q,np.zeros((3,3)))
            accepted_screw = _xi(accepted_p[self.pairs],accepted_R[self.pairs])
            self._check_extended_boundary_state(accepted_screw,reference_screw)
            chart_margin = min(chart_margin,float(np.pi-np.max(np.linalg.norm(accepted_screw[:,3:],axis=1))))
            full = self.q_full(q)
            work_p += .5*float(np.sum((prior[:,:3]+reaction[:,:3])*self.target[:,:3]))*(t-pt)*self.energy_ref
            work_f += .5*(pt+t)*float(np.sum(self.loads[:,:3]*(full[:,:3]-prev_q[:,:3])))*self.energy_ref
            prior,prev_q,pt = reaction,full,t
            if journal is not None:
                energy=float(self.evaluate(q,self.zero)[0])*self.energy_ref
                journal.save(journal.pending[1:],0,self._trust_negative_trials,self._trust_rejected_trials,
                             state=q,fraction=t,work=work_p+work_f,energy=energy)
            logging.getLogger(__name__).info("accepted finite load %d/%d; trust negative trials=%d; rejected=%d",
                i,self.steps,self._trust_negative_trials,self._trust_rejected_trials)
        P,R = self.geometry(q,np.zeros((3,3)))
        rest = _xi(P0[self.pairs],R0[self.pairs])
        current = _xi(P[self.pairs],R[self.pairs])
        delta = current-rest
        en = float(self.evaluate(q,self.zero)[0])*self.energy_ref
        modes = .5*self.K*delta**2*self.energy_ref
        recovered = float(modes.sum())
        if not np.isfinite([en,recovered,work_p,work_f]).all() or abs(recovered-en)>1e-8*max(en,recovered):
            raise ValueError("independent finite compatible screw energy mismatch")
        if en==0 and (np.any(self.target) or np.any(self.force)):
            raise ValueError("nonzero finite compatible excitation has unresolved energy")
        if abs(work_p+work_f-en)>5e-3*en:
            raise ValueError("finite compatible work not resolved at requested steps")
        gp = np.empty((self.groups,3))
        gp[self.owner] = P
        # Independent physical global equilibrium, component by component.
        loads = self.loads+reaction
        f_error=m_error=0.
        for ix in self.data.components:
            ff=loads[ix,:3]*self.fs
            mm=loads[ix,3:]*self.energy_ref
            moments=np.cross((gp[ix]-gp[ix[0]])*self.ls,ff)+mm
            f=float(np.linalg.norm(ff.sum(axis=0)))
            m=float(np.linalg.norm(moments.sum(axis=0)))
            fs=float(np.linalg.norm(ff,axis=1).sum())
            ms=float(np.linalg.norm(np.cross((gp[ix]-gp[ix[0]])*self.ls,ff),axis=1).sum()+np.linalg.norm(mm,axis=1).sum())
            if not np.isfinite([f,m,fs,ms]).all() or f>max(1e-12*self.fs,1e-6*fs) or m>max(1e-12*self.energy_ref,1e-6*ms):
                raise ValueError("finite compatible component physical equilibrium unresolved")
            f_error=max(f_error,f);m_error=max(m_error,m)
        geometry={};energy={};fields={};physical={}
        eligible=(self.shear_formulation=="timoshenko_consistent" and not self.data.rectangles)
        physical_reason=(None if eligible else "requires straight circular compatible consistent-shear sections")
        lens=np.linalg.norm(self.d,axis=1)
        # Conjugate effective section resultants of this SAME discrete energy.
        # The assumed-shear option's shear slots are not pointwise shear fields.
        strain=delta[:,:3]/lens[:,None]
        curvature=delta[:,3:]/(lens[:,None]*self.ls)
        resultants=self.K*delta*self.energy_ref
        resultants[:,:3]/=self.ls
        arc=np.linalg.norm(current[:,:3],axis=1)*self.ls
        initial=np.linalg.norm(rest[:,:3],axis=1)*self.ls
        chord=np.linalg.norm(P[self.pairs[:,1]]-P[self.pairs[:,0]],axis=1)*self.ls
        offsets=self._segment_offsets if self._variable_segments else np.arange(len(self.edge_ids)+1,dtype=np.int64)*self.sub
        counts=np.diff(offsets)
        if (not all(np.isfinite(a).all() for a in (strain,curvature,resultants,arc,initial))
            or np.any(initial<=0) or np.any(arc<=0) or np.any(arc<chord-1e-10*np.repeat(self.L,counts))):
            raise ValueError("unresolved finite compatible geometry/sections")
        gap=0.;rot_error=0.
        physical_rot=R@R0.transpose(0,2,1)
        rot_error=float(np.linalg.norm(physical_rot-physical_rot[self.representatives],axis=(1,2)).max())
        for k,(eid,chain) in enumerate(zip(self.edge_ids,self.chains)):
            b=slice(offsets[k],offsets[k+1])
            pos=P[chain]*self.ls
            err=float(abs(initial[b].sum()-self.L[k])/self.L[k])
            endpoint=float(np.max(np.linalg.norm(pos[[0,-1]]-(self.p[self.e[k]]+full[self.e[k],:3]*self.ls),axis=1)))
            gap=max(gap,endpoint)
            if err>1e-8 or endpoint>1e-7*self.L[k]:
                raise ValueError("finite compatible endpoint geometry unresolved")
            estimate=float(np.linalg.norm(self.represented[k]-self.data.exact_deltas[k]))
            geometry[eid]=(pos,initial[b].copy(),arc[b].copy(),estimate,err)
            a,sy,sz,to,by,bz=modes[b].sum(axis=0)
            energy[eid]=np.array([a,sy+sz,to,by+bz])
            if eligible and physical_reason is None:
                # Use the exact effective section values from this solve,
                # never graph attributes read after the solve or caller guesses.
                prop=self.data.properties[k]
                h=lens[b]*self.ls
                V2=np.sum(resultants[b,1:3]**2,axis=1)
                with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
                    Us=float(np.sum(V2*h/(2*.9*prop["G"]*prop["A"])))
                    dB=float(np.sum(V2*h**3/(24*prop["E"]*prop["Iy"])))
                terms=np.array([a,Us,to,by+bz+dB])
                if (prop["Iy"]!=prop["Iz"] or not np.isfinite(terms).all() or np.any(terms<0)
                        or not np.isclose(Us+dB,sy+sz,rtol=1e-9,atol=0.)
                        or not np.isclose(terms.sum(),energy[eid].sum(),rtol=1e-9,atol=0.)):
                    physical_reason="unresolved circular flexibility partition"
                    physical.clear()
                else:
                    physical[eid]=terms
            fields[eid]=(lens[b]*self.ls,strain[b].copy(),curvature[b].copy(),
                         resultants[b,:3].copy(),resultants[b,3:].copy())
        if not np.isfinite(rot_error) or rot_error>1e-8:
            raise ValueError("finite compatible weld rotation unresolved")
        # Return graph insertion order, identical to existing finite API.
        ids=self.ctrl.node_ids
        row={k:i for i,k in enumerate(self.ids)}
        order=[row[k] for k in ids]
        u=full[order,:3]*self.ls
        reactions=reaction[order].copy()
        reactions[:,:3]*=self.fs; reactions[:,3:]*=self.energy_ref
        world = self.data.origin+self.p
        floor=128*np.finfo(float).eps*max(self.ls,float(np.max(abs(world))))
        if not np.isfinite(world).all() or not np.isfinite(floor):
            raise ValueError("unresolved finite compatible world-coordinate scale")
        return dict(node_ids=ids,displacements_m=u,reactions=reactions,
            strain_energy_J=en,joint_gap_m=gap,joint_rotation_error=rot_error,
            force_residual_N=f_error,moment_residual_Nm=m_error,
            accepted_chart_margin=chart_margin,translation_resolution_m=floor,
            translation_above_roundoff_floor=bool(np.linalg.norm(u)>10*floor),
            stability_checked=False,edge_geometry=geometry,geometry_origin_m=self.data.origin,
            edge_strain_energy=energy,edge_section_fields=fields,
            edge_physical_strain_energy=physical,
            physical_energy_definition=("circular_flexibility_partition_v1" if eligible and physical_reason is None else None),
            physical_energy_unavailable_reason=physical_reason,
            imposed_work_J=work_p if self.has_prescribed else None,
            applied_force_work_J=work_f if self.has_force else None,
            globalization=self._globalization,trust_negative_trials=self._trust_negative_trials,
            trust_rejected_trials=self._trust_rejected_trials)


def solve(graph, *, length_unit, fixed_node_ids, forces_by_id=None,
          moments_by_id=None, material_override=None, subdivisions=4, load_steps=40,
          reference_tolerance_m=None, prescribed_displacements_m_by_id=None,
          fixed_rotation_node_ids=None, section_override=None,tangent_diagnostic=False,
          shear_formulation="screw",globalization="line-search",checkpoint_dir=None,workspace_limit_bytes=None):
    if reference_tolerance_m is not None or tangent_diagnostic or moments_by_id is not None:
        raise ValueError("finite compatible backend admits straight edges, no applied moments or tangent diagnostic")
    # Explicit memory admission preserves the previous default coordinate and
    # segment limits. The largest private trust solve also requires a journal.
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:
        raise ValueError("expected bounded three-dimensional frame")
    max_segments=_FINITE_COMPATIBLE_MAX_SEGMENTS
    max_coordinates=_FINITE_COMPATIBLE_MAX_COORDINATES
    if checkpoint_dir is not None and globalization!="trust-region":
        raise ValueError("finite checkpoint requires compatible trust-region")
    if workspace_limit_bytes is not None:
        if type(workspace_limit_bytes) is not int or not 512*_MIB<=workspace_limit_bytes<=6*1024*_MIB or globalization!="trust-region":
            raise ValueError("finite workspace_limit_bytes requires trust-region and 512 MiB..6 GiB")
        max_coordinates=_FINITE_TRUST_MAX_COORDINATES
        if checkpoint_dir is not None:
            max_coordinates=_FINITE_CHECKPOINT_MAX_COORDINATES;max_segments=_FINITE_CHECKPOINT_MAX_SEGMENTS
    edges=len(graph.edges);values=None
    if isinstance(subdivisions,Mapping):
        if len(subdivisions)!=edges or not 1<=edges<=max_segments:
            raise ValueError("subdivisions mapping requires exactly the stable original edge IDs")
        values={}
        for k,v in subdivisions.items():
            if (len(values)>=edges or not isinstance(k,Integral) or isinstance(k,(bool,np.bool_)) or k not in graph.edges or k in values):
                raise ValueError("subdivisions mapping requires exactly the stable original edge IDs")
            if not isinstance(v,Integral) or isinstance(v,(bool,np.bool_)) or not 1<=v<=8:
                raise ValueError("subdivisions mapping values must be integers from 1 to 8")
            values[int(k)]=int(v)
        if len(values)!=edges:raise ValueError("subdivisions mapping requires exactly the stable original edge IDs")
        segments=sum(values.values());subdivisions=1
    elif type(subdivisions) is int and 1<=subdivisions<=8:
        segments=edges*subdivisions
    else:raise ValueError("one bounded segment count or stable edge-ID mapping is required")
    coords=6*(len(graph.nodes)+segments-edges)
    if not 1<=segments<=max_segments or len(graph.nodes)>2*edges or coords>max_coordinates:
        raise ValueError("bounded compatible finite frame size")
    # Conservative per-state sparse assembly/solver allowance, not a guarantee
    # of total process RSS; continuation storage is bounded separately.
    if workspace_limit_bytes is not None and 256*_MIB+10240*coords+4096*segments>workspace_limit_bytes:
        raise ValueError("finite compatible workspace estimate exceeds budget")
    def strict_id(v):
        return isinstance(v,Integral) and not isinstance(v,(bool,np.bool_))
    for nid,node in graph.nodes.items():
        if not (strict_id(nid) and strict_id(node.node_id) and node.node_id==nid):
            raise ValueError("unresolved stable node identity")
        _reject_masked_coordinates(node.position,"node position")
    for eid,edge in graph.edges.items():
        if not (strict_id(eid) and strict_id(edge.edge_id) and edge.edge_id==eid
                and strict_id(edge.node_i) and strict_id(edge.node_j)
                and edge.node_i in graph.nodes and edge.node_j in graph.nodes):
            raise ValueError("unresolved stable edge identity")
        if edge.internal_points is not None and np.size(edge.internal_points):
            raise ValueError("finite compatible backend admits straight edges only")
    ctrl=prepare_nodal_controls(graph,fixed_node_ids=fixed_node_ids,forces_by_id=forces_by_id)
    fixed={ctrl.node_ids[i] for i in ctrl.fixed_rows}
    prescribed={}
    if prescribed_displacements_m_by_id is not None:
        dc=prepare_nodal_controls(graph,forces_by_id=prescribed_displacements_m_by_id)
        row={k:i for i,k in enumerate(dc.node_ids)}
        prescribed={int(k):np.asarray(dc.forces[row[k]]) for k in prescribed_displacements_m_by_id}
    rotation_fixed=set()
    if fixed_rotation_node_ids is not None:
        rc=prepare_nodal_controls(graph,fixed_node_ids=fixed_rotation_node_ids)
        rotation_fixed={rc.node_ids[i] for i in rc.fixed_rows}
    if fixed&set(prescribed) or not rotation_fixed<=set(prescribed):
        raise ValueError("conflicting displacement or rotation controls")
    row={k:i for i,k in enumerate(ctrl.node_ids)}
    if any(np.any(ctrl.forces[row[k]]) for k in prescribed):
        raise ValueError("applied force conflicts with imposed translation")
    data=_prepare(graph,length_unit,material_override,section_override,subdivisions,load_steps,ctrl,
                  max_segments=max_segments,max_coordinates=max_coordinates)
    counts=None if values is None else np.array([values[k] for k in data.edge_ids],dtype=np.int32)
    return _FiniteCell(data,ctrl,prescribed,rotation_fixed,shear_formulation,globalization,
                       _segment_counts=counts,max_coordinates=max_coordinates).run_finite(checkpoint_dir)
