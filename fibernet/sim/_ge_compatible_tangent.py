# SPDX-License-Identifier: MIT
"""Private finite-difference conservative compatible-coordinate tangent."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ._ge_tangent_interval import directed_spd, negative_rayleigh, check_binary64

def _xi(p, R):
    A = np.swapaxes(R[...,0,:,:], -1, -2)
    phi = Rotation.from_matrix((A @ R[...,1,:,:]).reshape(-1,3,3)).as_rotvec().reshape(p.shape[:-2]+(3,))
    theta = np.linalg.norm(phi, axis=-1)
    # The finite perturbations must stay on the same resolved principal branch.
    if not np.isfinite(theta).all() or np.any(theta >= np.pi-5e-4):
        raise ValueError("principal SE(3) log branch unresolved for tangent samples")
    y = np.einsum('...ij,...j->...i', A, p[...,1,:]-p[...,0,:])
    z1 = np.cross(phi,y)
    z2 = np.cross(phi,z1)
    coef = np.full_like(theta,1/12.)
    sel = theta > 1e-4
    coef[sel] = (1-.5*theta[sel]/np.tan(.5*theta[sel]))/theta[sel]**2
    coef[~sel] += theta[~sel]**2/720+theta[~sel]**4/30240
    return np.concatenate((y-.5*z1+coef[...,None]*z2,phi),axis=-1)

def diagnose(m,U,charts,reps,native_chains,edge_sections,fix,pres,rotation_fixed,length_ref,normalized_m):
    """Return compact evidence, not a physical stability certificate."""
    out = dict(status="unresolved", free_dofs=None, relative_step_difference=None,
               coarse_sign=None, fine_sign=None, reason=None)
    if any(np.any(v) for v in normalized_m.values()):
        return dict(out,reason="applied moment potential not admitted")
    try:
        check_binary64()
        nodes=list(charts)
        idx={k:i for i,k in enumerate(nodes)}
        ref=np.array([m.GetNodeParameter(k,'referenceCoordinates') for k in nodes],float)
        pr=ref[:,:3]
        Rr=Rotation.from_euler('XYZ',ref[:,3:]).as_matrix()
        p0=np.array([m.GetNodeOutput(k,U.Position) for k in nodes],float)
        R0=np.array([m.GetNodeOutput(k,U.RotationMatrix).reshape(3,3) for k in nodes],float)
        groups=[]
        fixed_slots={}
        for gid,ns in reps.items():
            grp=[idx[n] for n,_,_ in ns]
            ig=len(groups); groups.append(grp)
            k=grp[0]
            # Project the already validated equilibrium onto a common welded pose.
            # A fixed spatial translation/rotation removes exactly its chart slots.
            p=p0[k].copy()
            Q=R0[k]@Rr[k].T
            constrained=0
            if gid in fix:
                p=pr[k]; Q=np.eye(3); constrained=6
            elif gid in pres:
                p=pr[k]+np.asarray(pres[gid])/length_ref
                constrained=3
                if gid in rotation_fixed:
                    Q=np.eye(3); constrained=6
            fixed_slots[ig]=constrained
            p0[grp]=p
            R0[grp]=Q@Rr[grp]
        used={n for grp in groups for n in grp}
        groups.extend([[i] for i in range(len(nodes)) if i not in used])
        owner=np.zeros(len(nodes),int)
        for ig,grp in enumerate(groups):
            owner[grp]=ig
        free=[(ig,j) for ig in range(len(groups)) for j in range(fixed_slots.get(ig,0),6)]
        out["free_dofs"]=len(free)
        if not free:
            return dict(out,reason="no free compatible coordinates")
        if len(free)>6150:
            return dict(out,reason="diagnostic coordinate budget")
        free_index={k:i for i,k in enumerate(free)}
        secs=[]
        for eid,chain in native_chains.items():
            for j,(o,L,d) in enumerate(edge_sections[eid]):
                ab=[idx[chain[j]],idx[chain[j+1]]]
                rest=_xi(pr[ab],Rr[ab])
                delta=_xi(p0[ab],R0[ab])-rest
                E=.5*np.dot(d,delta**2)/L
                native=float(np.asarray(m.GetObjectOutputBody(o,U.PotentialEnergy,[0,0,0])).reshape(-1)[0])
                if not np.isfinite([E,native]).all() or abs(E-native)>max(1e-12,1e-8*abs(native)):
                    return dict(out,reason="compatible section energy check unresolved")
                secs.append((ab,L,d,rest))
        HH=[]
        signs=[]
        for h in (1e-4,5e-5):
            ii=[];jj=[];vv=[]
            for ab,L,d,rest in secs:
                slots=[(k,j) for k,i in enumerate(ab) for j in range(6) if (owner[i],j) in free_index]
                glob=np.array([free_index[(owner[ab[k]],j)] for k,j in slots],int)
                n=len(glob)
                if not n:
                    continue
                V=np.eye(n)*h
                samples=[np.zeros(n)]
                for i in range(n):
                    samples.extend([V[i],-V[i]])
                pairs=[]
                for i in range(n):
                    for j in range(i):
                        pairs.append((i,j));samples.extend([V[i]+V[j],V[i]-V[j],-V[i]+V[j],-V[i]-V[j]])
                samples=np.asarray(samples)
                Z=np.zeros((len(samples),2,6))
                for i,(k,j) in enumerate(slots):
                    Z[:,k,j]=samples[:,i]
                P=p0[ab][None]+Z[:,:,:3]
                RR=Rotation.from_rotvec(Z[:,:,3:].reshape(-1,3)).as_matrix().reshape(len(samples),2,3,3)@R0[ab][None]
                delta=_xi(P,RR)-rest
                en=.5*np.sum(delta**2*d,axis=1)/L
                Q=np.zeros((n,n))
                for i in range(n):
                    ep,em=en[1+2*i:3+2*i]
                    Q[i,i]=(ep+em-2*en[0])/h**2
                for k,(i,j) in enumerate(pairs):
                    A,B,C,D=en[1+2*n+4*k:1+2*n+4*(k+1)]
                    Q[i,j]=Q[j,i]=(A-B-C+D)/(4*h*h)
                ii.extend(np.repeat(glob,n));jj.extend(np.tile(glob,n));vv.extend(Q.ravel())
            Hraw=coo_matrix((vv,(ii,jj)),shape=(len(free),len(free))).tocsr()
            H=((Hraw+Hraw.T)*.5).tocsr()
            H.sum_duplicates(); H.eliminate_zeros(); H.sort_indices()
            if not np.isfinite(H.data).all() or (H-H.T).nnz:
                raise ValueError("invalid finite-difference matrix")
            HH.append(H)
            scale=1/np.sqrt(np.maximum(abs(H.diagonal()),np.finfo(float).tiny))
            D=diags(scale)
            A=(D@H@D).tocsc()
            lu=splu(A,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                    options={'SymmetricMode':True,'Equil':False})
            if lu.L.nnz+lu.U.nnz>2_000_000:
                raise ValueError("diagnostic factor fill budget")
            if sum(int(x)**2 for x in np.diff(lu.L.tocsc().indptr))>8_000_000:
                raise ValueError("diagnostic product work budget")
            if not np.array_equal(lu.perm_r,lu.perm_c):
                signs.append("unresolved")
            elif np.all(lu.U.diagonal()>0):
                signs.append("positive" if directed_spd(H,scale,lu)["proved"] else "unresolved")
            else:
                signs.append("negative" if negative_rayleigh(H,scale,lu)["proved"] else "unresolved")
        out["coarse_sign"],out["fine_sign"]=signs
        norm=float(np.linalg.norm(HH[1].data))
        if not np.isfinite(norm) or norm==0:
            return dict(out,reason="zero or nonfinite finite-difference norm")
        diff=float(np.linalg.norm((HH[1]-HH[0]).data)/norm)
        if not np.isfinite(diff):
            return dict(out,reason="nonfinite finite-difference change")
        out["relative_step_difference"]=diff
        if signs[0]==signs[1] and signs[0] in ("positive","negative"):
            return dict(out,status=signs[0],reason=None)
        return dict(out,reason="stored-matrix signs not jointly resolved")
    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError,MemoryError):
        return dict(out,reason="optional tangent numerical analysis unresolved")
