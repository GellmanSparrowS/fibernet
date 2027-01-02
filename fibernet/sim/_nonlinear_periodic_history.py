# SPDX-License-Identifier: MIT
"""Compatible periodic section-Maxwell history on the existing native GE owner.
Local generalized strain is linear in each edge clock per increment, not
necessarily physical time; independently refine mechanical history steps."""
import hashlib
import math
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import _compatible_periodic_geometrically_exact as cp
from ._linear_periodic_history import PeriodicFrameHistory, _freeze, _normalize_history
from ._section_history_ramp import (_ramp_coefficients, _ramp_trial, _ClockLaw,
                                    _normalize_reduced_times, _reduced_time_preflight)
from ._ge_checkpoint_journal import (_exclusive, _regular, _unique_json,
    _reject_constant, _atomic_write, _MAX_STATE_BYTES, _MAX_MANIFEST_BYTES, _DIGEST)

# Bounded initial native domain. The linear history's larger limits remain separate.
_MAX_SEGMENTS = 165_000
_MAX_STATE_SCALARS = 2_000_000
_MAX_SEGMENT_STEPS = 4_000_000
_ORDER = ("xx", "yy", "zz", "yz", "xz", "xy")


def _macro(v):
    a,b,c,d,e,f=v
    return cp._tensor(np.array([[a,f/2,e/2],[f/2,b,d/2],[e/2,d/2,c]]))


def _potential(q,d,R,K,shift,M):
    z=cp._strain(q,d,R,M)-shift
    return .5*(K*z*z).sum()


_EN=torch.func.vmap(_potential,in_dims=(0,0,0,0,0,None))
_GR=torch.func.vmap(torch.func.grad(_potential),in_dims=(0,0,0,0,0,None))
_HE=torch.func.vmap(torch.func.hessian(_potential),in_dims=(0,0,0,0,0,None))
_MG=torch.func.vmap(torch.func.grad(_potential,argnums=5),in_dims=(0,0,0,0,0,None))
_ST=torch.func.vmap(cp._strain,in_dims=(0,0,0,None))


def _relative_potential(x,d,R,K,shift):
    q=torch.cat((torch.zeros_like(x[:3]),x[3:6],x[:3],x[6:9]))
    return _potential(q,d,R,K,shift,torch.zeros_like(R))


def _relative_grad_value(x,d,R,K,shift):
    g,e=torch.func.grad_and_value(_relative_potential)(x,d,R,K,shift)
    return g,(g,e)


_RELATIVE_EGH=torch.func.vmap(torch.func.jacrev(_relative_grad_value,has_aux=True))


def _fused(q,d,R,K,shift,M):
    du=(M@d[...,None])[...,0]+q[:,6:9]-q[:,:3]
    x=torch.cat((du,q[:,3:6],q[:,9:12]),dim=1)
    H,(g,E)=_RELATIVE_EGH(x,d,R,K,shift)
    i=cp._RELATIVE_INDEX
    s=cp._RELATIVE_SIGN
    return E,g[:,i]*s,H[:,i[:,None],i[None,:]]*(s[:,None]*s[None,:]),g[:,:3,None]*d[:,None,:]


def _hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                    allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def _source_binding():
    directory=Path(__file__).resolve().parent
    names=("_nonlinear_periodic_history.py","_section_history_ramp.py",
           "_linear_periodic_history.py","_compatible_periodic_geometrically_exact.py",
           "_ge_trust_region.py","_ge_periodic_input.py","_ge_periodic_reference.py",
           "_ge_compatible_tangent.py","_ge_frame_common.py","_ge_checkpoint_journal.py",
           "_ge_history_tangent_certificate.py","_ge_tangent_interval.py")
    out={n:_file_hash(directory/n) for n in names}
    out["core/viscoelastic.py"]=_file_hash(directory.parent/"core"/"viscoelastic.py")
    return out


def _checkpoint_identity(cell,data,t,hist,groups,sub):
    import scipy,pyamg
    return dict(version=1,source=_source_binding(),numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,pyamg=pyamg.__version__,
                history=_hash(t)+_hash(hist),subdivisions=sub,
                geometry=_hash(data.positions)+_hash(data.edge_rows)+_hash(data.shifts)+_hash(data.cell)
                +_json_hash([int(k) for k in data.node_ids])+_json_hash([int(k) for k in data.edge_ids]),
                stiffness=_hash(cell.K),
                groups=[dict(clock_id=law.clock_id,eq=law.equilibrium_modulus,branches=[list(pair) for pair in law.branches],
                             segment_rows=_hash(ix)) for law,ix in groups.items()])



def _tangent_stability(H,owner=None):
    """Reject resolved negative or near-null small tangents; bounded large screen."""
    from scipy import sparse
    from scipy.linalg import eigvalsh
    n=H.shape[0]
    if not n or H.shape!=(n,n) or not np.isfinite(H.data).all():
        raise ValueError("unresolved compatible tangent")
    diag=H.diagonal()
    if np.any(diag<=0):
        raise ValueError("nonpositive compatible tangent diagonal")
    D=1/np.sqrt(diag)
    A=(sparse.diags(D)@H@sparse.diags(D)).tocsr()
    defect=A-A.T
    if not np.isfinite(A.data).all() or np.linalg.norm(defect.data)>1e-12*max(np.linalg.norm(A.data),1e-30):
        raise ValueError("unresolved compatible tangent symmetry")
    A=((A+A.T)*.5).tocsr()
    row_bound=float(np.max(np.asarray(abs(A).sum(axis=1)).ravel()))
    margin=128*np.finfo(float).eps*n*max(row_bound,1.)
    if n<=4000:
        dense=A.toarray()
        lo=float(eigvalsh(dense,subset_by_index=[0,0],check_finite=False)[0])
        if not np.isfinite(lo) or lo<=margin:
            raise ValueError("nonpositive or unresolved compatible tangent stability")
        return "positive_numerical"
    if owner is not None:
        from ._ge_history_tangent_certificate import _certify_condensed
        if _certify_condensed(owner,H) is not None:
            return "positive_stored_tangent"
    # A positive Ritz value is only an upper bound on the true minimum.
    # Large cells without a certificate remain explicitly unverified.
    rng=np.random.default_rng(109)
    v=rng.normal(size=n);v/=np.linalg.norm(v)
    Q=np.empty((n,24));AQ=np.empty_like(Q);count=0
    for k in range(Q.shape[1]):
        Q[:,k]=v;av=A@v;AQ[:,k]=av;count=k+1
        V=Q[:,:count];r=av-V@(V.T@av);r-=V@(V.T@r)
        norm=np.linalg.norm(r)
        if not np.isfinite(norm):
            raise ValueError("unresolved tangent curvature screen")
        if norm<1e-13:break
        v=r/norm
    V=Q[:,:count];T=V.T@AQ[:,:count];T=(T+T.T)*.5
    _,vectors=np.linalg.eigh(T)
    mode=V@vectors[:,0];mode/=np.linalg.norm(mode)
    rayleigh=float(mode@(A@mode))
    if not np.isfinite(rayleigh) or rayleigh < -margin:
        raise ValueError("negative compatible tangent curvature")
    return "unresolved"


def _material_balance_ok(work,stored,diss,work_scale,steps):
    # Preserve the relative physics gate; allow only bounded binary64
    # summation roundoff from the accumulated absolute work excursion.
    residual=abs(work-stored-diss)
    eps=np.finfo(float).eps
    gamma=steps*eps/(1-steps*eps)
    roundoff=(8*gamma+64*eps)*max(work_scale,abs(work),stored+diss)
    bound=1e-8*max(abs(work)+stored+diss,1e-30)+roundoff
    return bool(np.isfinite([residual,roundoff,bound,work_scale]).all() and residual<=bound)


def _verify_prefix_rows(rows,t,hist,volume,allowed_stability):
    """Check prefix structure, finite balances, nonnegative cumulative dissipation."""
    keys={"time_s","strain","stress","ledger","force","moment","relative","local_identity","iterations","tangent_stability"}
    if not isinstance(rows,list) or not 0<len(rows)<len(t):
        raise ValueError("invalid history checkpoint prefix")
    def numbers(values,size):
        if (not isinstance(values,list) or len(values)!=size
                or any(type(x) not in (int,float) for x in values)):
            raise ValueError("invalid history checkpoint numeric row")
        vals=np.asarray(values,dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError("nonfinite history checkpoint row")
        return vals
    last=np.zeros(6)
    diss=external=external_scale=previous_work=work_scale=0.
    for h,row in enumerate(rows,1):
        if not isinstance(row,dict) or set(row)!=keys or type(row["iterations"]) is not int or row["iterations"]<0 or row["tangent_stability"] not in allowed_stability:
            raise ValueError("invalid history checkpoint row structure")
        time= numbers([row["time_s"]],1)[0]
        strain=numbers(row["strain"],6)
        stress=numbers(row["stress"],6)
        ledger=numbers(row["ledger"],4)
        diag=numbers([row["force"],row["moment"],row["relative"],row["local_identity"]],4)
        if time!=t[h] or not np.array_equal(strain,hist[h]):
            raise ValueError("unresolved history checkpoint position")
        stored,current_diss,work,reported_external=ledger
        if min(stored,current_diss,*diag)<0 or current_diss<diss or max(diag[:3])>1e-7 or diag[3]>1e-8:
            raise ValueError("history checkpoint prefix physical integrity mismatch")
        work_scale+=abs(work-previous_work)
        if not _material_balance_ok(work,stored,current_diss,work_scale,h):
            raise ValueError("history checkpoint prefix material integrity mismatch")
        increment=float(.5*(last+stress)@(hist[h]-hist[h-1])*volume)
        external+=increment;external_scale+=abs(increment)
        tol=128*np.finfo(float).eps*max(abs(external),abs(reported_external),external_scale,np.finfo(float).tiny)
        if (not np.isfinite([external,external_scale,tol]).all()
                or abs(external-reported_external)>tol):
            raise ValueError("history checkpoint prefix work integrity mismatch")
        last=stress;diss=current_diss;previous_work=work
    return work_scale


def _verify_saved_endpoint(owner,q,z,stress,ledger,states,groups,macro,rest,work_scale,step,dt_by_count,expected_stability):
    """Reconstruct the accepted endpoint from saved branch states and geometry."""
    K=owner.K
    pos,rot=owner.geometry(q,macro.numpy())
    actual=cp._xi(pos[owner.pairs],rot[owner.pairs])-rest
    kin=np.linalg.norm(actual-z)/max(np.linalg.norm(actual),np.linalg.norm(z),1e-30)
    stored_terms=[]
    section_stress=np.empty_like(z)
    Keff=np.empty_like(K)
    shift_array=np.empty_like(z)
    for law,ix in groups.items():
        d=states[law]
        mods=np.asarray([e for e,_ in law.branches])[:,None,None]
        section_stress[ix]=law.equilibrium_modulus*actual[ix]+np.sum(mods*d,axis=0)
        stored_terms.append(float(.5*np.sum(K[ix]*(law.equilibrium_modulus*actual[ix]**2+
                                     np.sum(mods*d*d,axis=0))))*owner.energy_ref)
        tangent=_ramp_coefficients(law,dt_by_count[law.clock_id])[-1]
        Keff[ix]=K[ix]*tangent
        shift_array[ix]=actual[ix]-section_stress[ix]/tangent
    stored=math.fsum(stored_terms)
    # Reconstruct both endpoint stress and its algorithmic tangent, not the
    # instantaneous modulus. No history integration or equilibrium re-solve.
    shift=cp._tensor(shift_array)
    owner.KT=cp._tensor(Keff)
    owner._energy=lambda q,d,R,k,M:_EN(q,d,R,k,shift,M)
    owner._grad=lambda q,d,R,k,M:_GR(q,d,R,k,shift,M)
    owner._hess=lambda q,d,R,k,M:_HE(q,d,R,k,shift,M)
    owner._macro_grad=lambda q,d,R,k,M:_MG(q,d,R,k,shift,M)
    def batch_ops(b):
        st=shift[b]
        return tuple((lambda f:lambda q,d,R,k,M:f(q,d,R,k,st,M))(fn)
                     for fn in (_EN,_GR,_HE,_MG))
    owner._batch_operators=batch_ops
    current,_,force,moment,relative=owner._physical_equilibrium_diagnostics(q,macro)
    owner.path_errors(q,macro.numpy())
    energy_error=abs(stored-ledger[0])/max(stored,abs(ledger[0]),1e-30)
    stress_error=np.linalg.norm(current-stress)/max(np.linalg.norm(current),np.linalg.norm(stress),1e-30)
    diagnostics=(kin,energy_error,stress_error,force,moment,relative)
    if (not np.isfinite(diagnostics).all() or min(ledger[0],ledger[1])<0
            or max(diagnostics)>1e-7 or not _material_balance_ok(ledger[2],ledger[0],ledger[1],work_scale,step)):
        raise ValueError("history checkpoint endpoint physical integrity mismatch")
    _,_,_,H=owner.evaluate(q,macro,True)
    if _tangent_stability(H,owner)!=expected_stability:
        raise ValueError("history checkpoint tangent stability integrity mismatch")


def _write_checkpoint(root,source_identity,step,rows,q,z,last,ledger,states):
    if not isinstance(source_identity,dict):
        raise ValueError("unresolved checkpoint identity")
    row_sha=_json_hash(rows)
    identity_sha=_json_hash(source_identity)
    with tempfile.NamedTemporaryFile(dir=root,prefix="state-",suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
        np.savez(f,q=q,z=z,last=last,ledger=np.asarray(ledger),
                 row_sha=np.asarray(row_sha),identity_sha=np.asarray(identity_sha),
                 **{f"group_{i}":x for i,x in enumerate(states.values())})
        f.flush()
        os.fsync(f.fileno())
    digest=_file_hash(tmp)
    dest=root/("state-"+digest+".npz")
    if dest.exists() or dest.is_symlink():
        if dest.is_symlink() or not dest.is_file() or _file_hash(dest)!=digest:
            raise ValueError("checkpoint state collision")
        tmp.unlink()
    else:
        os.replace(tmp,dest)
    m=dict(identity=source_identity,accepted=step,state=dest.name,sha256=digest,rows=rows)
    data=json.dumps(m,sort_keys=True,allow_nan=False).encode()
    if len(data)>_MAX_MANIFEST_BYTES:
        raise ValueError("history checkpoint manifest budget")
    _atomic_write(root/"manifest.json",data)


def solve(graph,cell,image_shift,*,length_unit,times_s,macro_strain_history,
          viscoelastic_material,poissons_ratio,beam_model,subdivisions,checkpoint_dir,reduced_times_s=None):
    args=dict(length_unit=length_unit,times_s=times_s,macro_strain_history=macro_strain_history,
              viscoelastic_material=viscoelastic_material,poissons_ratio=poissons_ratio,
              beam_model=beam_model,subdivisions=subdivisions,checkpoint_dir=checkpoint_dir,
              reduced_times_s=reduced_times_s)
    if checkpoint_dir is None:
        return _solve(graph,cell,image_shift,**args)
    root=Path(checkpoint_dir)
    root.mkdir(parents=True,exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("history checkpoint must be a local directory")
    if not (root/"manifest.json").exists() and any(p.name!="writer.lock" for p in root.iterdir()):
        raise ValueError("expected empty history checkpoint directory")
    with _exclusive(root):
        return _solve(graph,cell,image_shift,**args)


def _solve(graph,cell,image_shift,*,length_unit,times_s,macro_strain_history,
           viscoelastic_material,poissons_ratio,beam_model,subdivisions,checkpoint_dir,reduced_times_s=None):
    if beam_model!="timoshenko":
        raise ValueError("geometrically_exact history requires beam_model='timoshenko'")
    if type(subdivisions) is not int or not 1<=subdivisions<=8:
        raise ValueError("geometrically_exact history requires explicit subdivisions from 1 to 8")
    ref,(t,hist,norm_laws,active)=_normalize_history(
        graph,times_s,macro_strain_history,viscoelastic_material,poissons_ratio,
        check_physical_time_tangents=reduced_times_s is None)
    # Physical time controls macro work. Local material clocks control the
    # analytic ramp coefficients only; both grids share endpoints.
    segments=len(graph.edges)*subdivisions
    active*=subdivisions
    if (segments>_MAX_SEGMENTS or active>_MAX_STATE_SCALARS or
            segments*(len(t)-1)>_MAX_SEGMENT_STEPS):
        raise ValueError("geometrically_exact history resource budget")
    edge_clocks,clocks=_normalize_reduced_times(norm_laws,t,reduced_times_s)
    # Preflight all actual clock increments before building the native cell.
    if reduced_times_s is not None:
        _reduced_time_preflight(ref,norm_laws,edge_clocks,clocks,t)
    data,large=cp._prepare_compatible_data(graph,cell,image_shift,length_unit=length_unit,
        macro_strain=hist[np.argmax(np.linalg.norm(hist,axis=1))],material_override=ref,
        section_override=None,subdivisions=subdivisions,load_steps=8,tangent_diagnostic=False,
        max_coordinates=cp._LARGE_TRUST_MAX_COORDINATES)
    owner=cp._Cell(data,chunk_size=1024 if large else None,iterative=large,
        max_coordinates=cp._LARGE_TRUST_MAX_COORDINATES,shear_formulation="timoshenko_consistent",
        globalization="trust-region")
    if len(owner.pairs)!=segments or len(owner.edge_ids)!=len(graph.edges):
        raise ValueError("unresolved history segment mapping")
    K=owner.K.copy()
    groups={}
    for i,key in enumerate(k for edge in owner.edge_ids for k in [int(edge)]*subdivisions):
        groups.setdefault(_ClockLaw(norm_laws[key],edge_clocks[key]),[]).append(i)
    groups={law:np.asarray(ix,np.int64) for law,ix in groups.items()}
    if reduced_times_s is not None and len(groups)>4096:
        raise ValueError("thermal material-clock family budget")
    def intervals(h):
        return {k:float(a[h]-a[h-1]) for k,a in clocks.items()}

    states={law:np.zeros((len(law.branches),len(ix),6)) for law,ix in groups.items()}
    if sum(x.size for x in states.values())!=active or sum(map(len,groups.values()))!=segments:
        raise ValueError("unresolved history state budget")
    hessian_mode=False
    evaluations=0
    latest_tangent=None
    native=owner.evaluate
    def evaluate(q,M,hessian=False):
        nonlocal hessian_mode,evaluations,latest_tangent
        hessian_mode=hessian
        evaluations+=int(hessian)
        try:
            result=native(q,M,hessian)
            if hessian:
                latest_tangent=(q.copy(),M.detach().numpy().copy(),result[3])
            return result
        finally:
            hessian_mode=False
    owner.evaluate=evaluate
    q=np.zeros(owner.n)
    z0=np.zeros_like(K)
    last=np.zeros(6)
    stored=diss=work=external=work_scale=0.
    rest=cp._xi(owner.refp[owner.pairs],owner.refR[owner.pairs])
    rows=[]
    start=0
    root=None
    if checkpoint_dir is not None:
        root=Path(checkpoint_dir)
        root.mkdir(parents=True,exist_ok=True)
        if root.is_symlink():
            raise ValueError("history checkpoint must be a regular directory")
        manifest=root/"manifest.json"
        source_identity=_checkpoint_identity(owner,data,t,hist,groups,subdivisions)
        source_identity["thermal_clocks"]={str(k):_hash(a) for k,a in sorted(clocks.items())}
        if manifest.is_symlink() or (manifest.exists() and not manifest.is_file()):
            raise ValueError("invalid history checkpoint manifest")
        if not manifest.exists() and any(p.name!="writer.lock" for p in root.iterdir()):
            raise ValueError("expected empty history checkpoint directory")
        # Bound both compressed and expanded state to the expected array sizes.
        state_limit=min(_MAX_STATE_BYTES, q.nbytes+z0.nbytes+last.nbytes+
                        sum(v.nbytes for v in states.values())+4096+512*len(states))
        if manifest.exists():
            _regular(manifest)
            if manifest.stat().st_size>_MAX_MANIFEST_BYTES:
                raise ValueError("history checkpoint manifest budget")
            m=json.loads(manifest.read_text(),object_pairs_hook=_unique_json,
                         parse_constant=_reject_constant)
            if m.get("identity")!=source_identity:
                raise ValueError("history checkpoint identity mismatch")
            sha=m.get("sha256")
            if not isinstance(sha,str) or not _DIGEST.fullmatch(sha) or m.get("state")!="state-"+sha+".npz":
                raise ValueError("invalid history checkpoint name")
            f=root/m["state"]
            if not f.is_file() or f.is_symlink() or f.stat().st_size>state_limit or _file_hash(f)!=sha:
                raise ValueError("history checkpoint state integrity mismatch")
            start=m["accepted"]
            rows=m["rows"]
            if type(start) is not int or not 0<start<len(t) or not isinstance(rows,list) or len(rows)!=start:
                raise ValueError("unresolved history checkpoint position")
            work_scale=_verify_prefix_rows(rows,t,hist,owner.volume,
                ("positive_numerical",) if owner.n<=4000 else ("positive_stored_tangent","unresolved") if owner.sub>1 and 6*len(owner.ids)-3<=4000 else ("unresolved",))
            with zipfile.ZipFile(f) as archive:
                names={v.filename for v in archive.infolist()}
                expected={"q.npy","z.npy","last.npy","ledger.npy","row_sha.npy","identity_sha.npy"}|{f"group_{i}.npy" for i in range(len(groups))}
                if names!=expected or len(archive.infolist())!=len(expected) or sum(v.file_size for v in archive.infolist())>state_limit:
                    raise ValueError("history checkpoint array budget")
            with np.load(f,allow_pickle=False) as z:
                if str(z["row_sha"])!=_json_hash(rows) or str(z["identity_sha"])!=_json_hash(source_identity):
                    raise ValueError("history checkpoint ledger/source integrity mismatch")
                q=z["q"]
                z0=z["z"]
                last=z["last"]
                saved_ledger=z["ledger"]
                states={law:z[f"group_{i}"] for i,law in enumerate(groups)}
                if saved_ledger.shape!=(4,) or any(
                        x.dtype!=np.dtype("float64") for x in
                        (q,z0,last,saved_ledger,*states.values())):
                    raise ValueError("invalid history checkpoint array type")
                stored,diss,work,external=map(float,saved_ledger)
            if (q.shape!=(owner.n,) or z0.shape!=K.shape or last.shape!=(6,)
                    or not all(v.shape==(len(law.branches),len(groups[law]),6)
                               for law,v in states.items())
                    or not all(np.isfinite(x).all() for x in
                               [q,z0,last,*states.values(),np.array([stored,diss,work,external])])
                    or not np.array_equal(last,rows[-1]["stress"])
                    or not np.array_equal([stored,diss,work,external],rows[-1]["ledger"])):
                raise ValueError("invalid history checkpoint state")
            _verify_saved_endpoint(owner,q,z0,last,[stored,diss,work,external],
                                   states,groups,_macro(hist[start]),rest,work_scale,start,intervals(start),rows[-1]["tangent_stability"])
    for h in range(start+1,len(t)):
        dt_by_count=intervals(h)
        Keff=np.empty_like(K)
        shift=np.empty_like(K)
        coefficients={}
        for law,ix in groups.items():
            c=_ramp_coefficients(law,dt_by_count[law.clock_id])
            coefficients[law]=c
            mods,_,decay,phi,*_=c
            tangent=c[-1]
            bias=np.sum(mods[:,None,None]*(decay[:,None,None]*states[law]-
                       phi[:,None,None]*z0[ix]),axis=0)
            Keff[ix]=K[ix]*tangent
            shift[ix]=-bias/tangent
        st=cp._tensor(shift)
        owner.KT=cp._tensor(Keff)
        owner._energy=lambda q,d,R,k,M:_EN(q,d,R,k,st,M)
        owner._grad=lambda q,d,R,k,M:_GR(q,d,R,k,st,M)
        owner._hess=lambda q,d,R,k,M:_HE(q,d,R,k,st,M)
        owner._macro_grad=lambda q,d,R,k,M:_MG(q,d,R,k,st,M)
        def batch_ops(b):
            sb=st[b]
            if hessian_mode:
                cache=[]
                def get(q,d,R,k,M):
                    if not cache:
                        cache.append(_fused(q,d,R,k,sb,M))
                    return cache[0]
                return tuple((lambda j:lambda q,d,R,k,M:get(q,d,R,k,M)[j])(i)
                             for i in range(4))
            return tuple((lambda f:lambda q,d,R,k,M:f(q,d,R,k,sb,M))(fn)
                         for fn in (_EN,_GR,_HE,_MG))
        owner._batch_operators=batch_ops
        evaluations=0
        M=_macro(hist[h])
        q,_,stress,_,force,moment,relative=owner.equilibrium(q,M)
        if latest_tangent is None or not np.array_equal(latest_tangent[0],q) or not np.array_equal(latest_tangent[1],M.numpy()):
            _,_,_,H=owner.evaluate(q,M,True)
        else:
            H=latest_tangent[2]
        stability=_tangent_stability(H,owner)
        latest_tangent=None
        del H
        owner.path_errors(q,M.numpy())
        z=_ST(owner.local(q),owner.DT,owner.RT,M).detach().numpy()
        pos,rot=owner.geometry(q,M.numpy())
        zz=cp._xi(pos[owner.pairs],rot[owner.pairs])-rest
        kin=np.linalg.norm(z-zz)/max(np.linalg.norm(z),np.linalg.norm(zz),1e-30)
        work_terms=[];diss_terms=[];energy_terms=[];local=0.
        trial={}
        for law,ix in groups.items():
            result=_ramp_trial(law,z[ix],z0[ix],states[law],dt_by_count[law.clock_id],coefficients[law])
            w=result["endpoint_work_density"]
            de=result["stored_energy_increment_density"]
            di=result["physical_dissipation_density"]
            local_ratio=float(np.max(abs(w-de-di)/np.maximum(abs(w)+abs(de)+abs(di),1e-100)))
            local=max(local,local_ratio)
            if np.any(di<0) or np.any(result["stored_energy_density"]<0):
                raise ValueError("nonpassive section history")
            strength=K[ix]*result["stress"]
            expected=Keff[ix]*(z[ix]-shift[ix])
            if np.linalg.norm(strength-expected)>1e-12*max(np.linalg.norm(strength),1e-30):
                raise ValueError("unresolved history endpoint stress consistency")
            work_terms.append(float(np.sum(K[ix]*w))*owner.energy_ref)
            diss_terms.append(float(np.sum(K[ix]*di))*owner.energy_ref)
            energy_terms.append(float(np.sum(K[ix]*result["stored_energy_density"]))*owner.energy_ref)
            trial[law]=result["elastic_branch_strain"]
        ws=math.fsum(work_terms);ds=math.fsum(diss_terms);es=math.fsum(energy_terms)
        previous_stress=last
        new_work=work+ws
        new_diss=diss+ds
        new_ext=external+float(.5*(previous_stress+stress)@(hist[h]-hist[h-1])*owner.volume)
        work_scale+=abs(new_work-work)
        if (not np.isfinite([es,new_diss,new_work,new_ext,force,moment,relative,kin,local]).all()
                or not np.isfinite(stress).all() or max(force,moment,relative,kin)>1e-7
                or local>1e-8 or not _material_balance_ok(new_work,es,new_diss,work_scale,h)):
            raise ValueError("unresolved geometrically exact history balance")
        # Commit only an independently checked equilibrium endpoint.
        states=trial
        z0=z
        last=stress
        stored,diss,work,external=es,new_diss,new_work,new_ext
        ledger=[stored,diss,work,external]
        rows.append(dict(time_s=float(t[h]),strain=hist[h].tolist(),stress=stress.tolist(),
                         ledger=ledger,force=float(force),moment=float(moment),relative=float(relative),
                         local_identity=local,iterations=evaluations,tangent_stability=stability))
        if root is not None:
            _write_checkpoint(root,source_identity,h,rows,q,z0,last,ledger,states)
    ledger=np.asarray([[0.,0.,0.,0.]]+[row["ledger"] for row in rows])
    stress=np.asarray([[0.]*6]+[row["stress"] for row in rows])
    gap=abs(ledger[-1,3]-ledger[-1,0]-ledger[-1,1])/max(
         ledger[-1,0]+ledger[-1,1],np.max(np.abs(ledger[:,3])),1e-30)
    fluct=owner.q_full(q)[:len(owner.ids)]
    return PeriodicFrameHistory(_freeze(t),_freeze(hist),_freeze(stress),
        *(_freeze(ledger[:,i]) for i in range(4)),
        *(_freeze(np.array([0.]+[row[k] for row in rows])) for k in
          ("force","moment","relative","local_identity")),
        float(gap),owner.volume,_ORDER,"timoshenko",tuple(row["iterations"] for row in rows),
        active,tuple(owner.ids),_freeze(fluct[:,:3]*owner.ls),_freeze(fluct[:,3:]),
        kinematics="geometrically_exact",subdivisions=subdivisions,
        tangent_stability=tuple(row["tangent_stability"] for row in rows),
        reduced_time_family_count=len(clocks) if reduced_times_s is not None else None)
