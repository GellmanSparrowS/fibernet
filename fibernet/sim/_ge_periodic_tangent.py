# SPDX-License-Identifier: MIT
"""Private compatible-periodic numerical tangent and Schur response."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
from ._ge_compatible_tangent import _xi

def _condensed_steps(P,R,p0,rest,aa,lens,diag,owner,groups,energy_ref,volume,VOIGT):
    """Numerical microscopic Hessian and macroscopic Schur complement.
    Every element uses all twelve independent endpoint perturbations. The
    macro perturbation of translations is affine in reference positions;
    rotations unchanged. Common segment translation eliminated analytically.
    Only use SPD numerical micro Hessian for a candidate tangent."""
    from ._ge_tangent_interval import directed_spd,negative_rayleigh,check_binary64
    check_binary64()
    Hs=[];out=[];N=6*groups-3
    for h in (1e-4,5e-5):
        ii=[];jj=[];vv=[];B=np.zeros((N,6));C=np.zeros((6,6))
        V=np.eye(12)*h;samples=[np.zeros(12)];pairs=[]
        for i in range(12):samples.extend([V[i],-V[i]])
        for i in range(12):
            for j in range(i):
                pairs.append((i,j));samples.extend([V[i]+V[j],V[i]-V[j],-V[i]+V[j],-V[i]-V[j]])
        Z=np.asarray(samples).reshape(-1,2,6)
        Rinc=Rotation.from_rotvec(Z[:,:,3:].reshape(-1,3)).as_matrix().reshape(-1,2,3,3)
        for k,(a,b) in enumerate(aa):
            q=_xi(P[[a,b]][None]+Z[:,:,:3],Rinc@R[[a,b]][None])-rest[k]
            en=.5*np.sum(diag[k]*q*q,axis=1)/lens[k];Q=np.zeros((12,12))
            for i in range(12):
                ep,em=en[1+2*i:3+2*i];Q[i,i]=(ep+em-2*en[0])/h**2
            for j,(a1,b1) in enumerate(pairs):
                A0,B0,C0,D0=en[25+4*j:25+4*(j+1)];Q[a1,b1]=Q[b1,a1]=(A0-B0-C0+D0)/(4*h*h)
            glob=np.r_[6*owner[int(a)]+np.arange(6),6*owner[int(b)]+np.arange(6)]-3
            keep=np.flatnonzero(glob>=0);gg=glob[keep]
            Qs=Q[np.ix_(keep,keep)];ii.extend(np.repeat(gg,len(gg)));jj.extend(np.tile(gg,len(gg)));vv.extend(Qs.ravel())
            W=np.zeros((12,6));relp=p0[[a,b]]-p0[[a,b]].mean(0)
            W[:3]=np.einsum("aij,j->ia",VOIGT,relp[0]);W[6:9]=np.einsum("aij,j->ia",VOIGT,relp[1])
            np.add.at(B,gg,(Q@W)[keep]);C+=W.T@Q@W
        H=coo_matrix((vv,(ii,jj)),shape=(N,N)).tocsr();H=(H+H.T)*.5;H.sum_duplicates();H.eliminate_zeros();H.sort_indices()
        if not np.isfinite(H.data).all() or not np.isfinite(B).all() or not np.isfinite(C).all():raise ValueError("nonfinite periodic tangent")
        Hs.append(H)
        scale=1/np.sqrt(np.maximum(abs(H.diagonal()),np.finfo(float).tiny));D=diags(scale)
        A=(D@H@D).tocsc();lu=splu(A,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,options={"SymmetricMode":True,"Equil":False})
        if lu.L.nnz+lu.U.nnz>2_000_000 or sum(int(x)**2 for x in np.diff(lu.L.tocsc().indptr))>8_000_000:raise ValueError("macro tangent factor budget")
        if not np.array_equal(lu.perm_r,lu.perm_c):out.append(dict(h=h,status="unresolved"));continue
        if not np.all(lu.U.diagonal()>0):
            out.append(dict(h=h,status="negative" if negative_rayleigh(H,scale,lu)["proved"] else "unresolved"));continue
        if not directed_spd(H,scale,lu)["proved"]:out.append(dict(h=h,status="unresolved"));continue
        X=scale[:,None]*lu.solve(scale[:,None]*B)
        resid=np.linalg.norm(H@X-B)/max(np.linalg.norm(B),1e-30)
        S=C-B.T@X;asym=np.linalg.norm(S-S.T)/max(np.linalg.norm(S),1e-30)
        if not np.isfinite(S).all() or resid>1e-7 or asym>1e-8:raise ValueError("macro tangent condensation closure")
        S=(S+S.T)*.5;out.append(dict(h=h,status="positive",macro_tangent_Pa=(S*energy_ref/volume).tolist(),linear_residual=float(resid),relative_symmetry_error=float(asym),eigs_Pa=np.linalg.eigvalsh(S*energy_ref/volume).tolist()))
    return out,Hs



def condensed_tangent(P,R,p0,rest,aa,lens,diag,owner,groups,energy_ref,volume,VOIGT):
    """Both stored microscopic tangents must resolve positive before condensation."""
    free=6*groups-3
    out=dict(status="unresolved",free_dofs=free,coarse_sign=None,fine_sign=None,
             relative_step_difference=None,reason=None,tangent_stiffness_Pa=None,
             condensed_relative_step_difference=None)
    if free<=0 or free>6150:
        return dict(out,reason="diagnostic coordinate budget")
    if np.min(lens)<.01:
        return dict(out,reason="native segment too short for bounded fixed-step tangent")
    try:
        steps,Hs=_condensed_steps(P,R,p0,rest,aa,lens,diag,owner,groups,energy_ref,volume,VOIGT)
        signs=[s["status"] for s in steps]
        out["coarse_sign"],out["fine_sign"]=signs
        norm=np.linalg.norm(Hs[1].data)
        diff=np.linalg.norm((Hs[1]-Hs[0]).data)/norm if norm>0 else np.nan
        if not np.isfinite(diff):
            return dict(out,reason="nonfinite finite-difference comparison")
        out["relative_step_difference"]=float(diff)
        if signs==["negative","negative"]:
            return dict(out,status="negative")
        if signs!=["positive","positive"]:
            return dict(out,reason="stored microscopic tangent signs not jointly resolved")
        coarse=np.asarray(steps[0]["macro_tangent_Pa"])
        fine=np.asarray(steps[1]["macro_tangent_Pa"])
        n=np.linalg.norm(fine)
        d=np.linalg.norm(coarse-fine)/n if n>0 else np.nan
        if not np.isfinite(d):
            return dict(out,reason="nonfinite condensed tangent comparison")
        out["condensed_relative_step_difference"]=float(d)
        if d>1e-5:
            return dict(out,status="positive",reason="condensed tangent step agreement not resolved")
        return dict(out,status="positive",tangent_stiffness_Pa=fine)
    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError,MemoryError):
        return dict(out,reason="optional periodic tangent numerical analysis unresolved")
