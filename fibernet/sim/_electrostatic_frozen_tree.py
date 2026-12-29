"""Portable pair-symmetric dual-tree fixed line charge prototype.
Same-sign clusters, parent-aware exclusions, exact/adaptive near line
integrals; far monopole is an approximation with energy Taylor bound.
No capacitance, contact, charge transfer, collector or dynamic guarantee.
"""
import numpy as np
from ._electrostatic_line import closest,distribution
from ._electrostatic_pairs import _rule
from ._electrostatic_tree import _MAX_APPROX_LINE_PAIRS,_MAX_EXACT_LINE_PAIRS,_MAX_ADAPTIVE_LINE_PAIRS,_MAX_FAR_CLUSTER_PAIRS,_MAX_VISITS

def hierarchical(seg,q,parent,radius,coefficient,theta=.25,leaf=12,segment_ids=None,plan=None,return_plan=False):
    seg=np.asarray(seg,dtype=np.float64);q=np.asarray(q,dtype=np.float64);parent=np.asarray(parent);radius=np.asarray(radius,dtype=np.float64)
    n=len(seg)
    sid=np.arange(n,dtype=np.uint64) if segment_ids is None else np.asarray(segment_ids)
    if sid.shape!=(n,) or sid.dtype.kind not in "iu" or len(np.unique(sid))!=n:raise ValueError("exact stable segment IDs required")
    if seg.shape!=(n,2,3) or q.shape!=(n,) or parent.shape!=(n,) or radius.shape!=(n,) or parent.dtype.kind not in "iu" or not np.isfinite(seg).all() or not np.isfinite(q).all() or not np.isfinite(radius).all() or np.any(radius<=0) or np.any(q==0) or not .02<=theta<=.7 or leaf<2 or not np.isfinite(coefficient) or coefficient<=0:raise ValueError("invalid line inputs")
    # Reference midpoint after common coordinate origin translation.
    seg=seg-seg[0,0];mid=seg.mean(axis=1);d=seg[:,1]-seg[:,0];length=np.linalg.norm(d,axis=1)
    if np.any(length<1e-12):raise ValueError("degenerate segments")
    nodes=[];members=[];far_records=[];leaf_records=[];far_energy=0.;bound=0.;far_pairs=0;near_i=[];near_j=[]
    if plan is not None:
        if not (np.array_equal(plan['q'],q) and np.array_equal(plan['parent'],parent) and np.array_equal(plan['radius'],radius) and np.array_equal(plan['sid'],sid)):raise ValueError('frozen plan identity mismatch')
        theta=plan['theta'];refseg=plan['seg']
    else:refseg=seg.copy()
    refmid=refseg.mean(1);reflen=np.linalg.norm(refseg[:,1]-refseg[:,0],axis=1)
    f=np.zeros_like(seg);near_energy=0.;near_count=0;approx_line_count=0;adaptive_count=0;visit_count=0
    def build(ix):
        mass=q[ix].sum();c=np.einsum("i,ij->j",q[ix]/mass,mid[ix]);u=mid[ix]-c
        # enclosing ball of the physical charged lines (including radius
        # for overlap avoidance), and weighted second spatial moment of line.
        support=float(np.max(np.linalg.norm(u,axis=1)+.5*length[ix]+radius[ix]))
        C=np.einsum("i,ij,ik->jk",q[ix]/mass,u,u)+np.einsum("i,ij,ik->jk",q[ix]/mass,d[ix],d[ix])/12
        m2=float(np.trace(C))
        k=len(nodes);members.append(ix.copy());node=dict(ix=ix,c=c,Q=mass,R=support,M2=m2,C=C,parents=set(map(int,parent[ix])),min_id=int(sid[ix].min()),children=None,F=np.zeros(3),B=np.zeros((3,3)));nodes.append(node)
        if len(ix)>leaf:
            # Rigid-motion-covariant median along a geometric diameter
            # direction, with stable exact IDs for near ties. This avoids
            # Cartesian-axis tree orientation bias. Partition decisions only
            # use centered geometry and invariants.
            pts=mid[ix];center=pts.mean(axis=0)
            def farthest(anchor):
                dd=np.einsum("ij,ij->i",pts-anchor,pts-anchor);mx=float(dd.max());tol=64*np.finfo(float).eps*max(mx,1e-30)
                candidates=np.flatnonzero(dd>=mx-tol)
                return int(candidates[np.argmin(sid[ix[candidates]])])
            i0=farthest(center);i1=farthest(pts[i0]);axis=pts[i1]-pts[i0];norm=np.linalg.norm(axis)
            if norm<=0:raise ValueError("coincident cluster centroids")
            proj=(pts-pts[i0])@(axis/norm);order=np.argsort(proj,kind="stable");pr=proj[order];tol=128*np.finfo(float).eps*max(norm,1e-30)
            # Tie groups sorted by stable IDs, independent of input row order.
            cuts=np.r_[0,np.flatnonzero(np.diff(pr)>tol)+1,len(order)]
            for i,j in zip(cuts[:-1],cuts[1:]):
                if j-i>1:order[i:j]=order[i:j][np.argsort(sid[ix[order[i:j]]],kind="stable")]
            o=ix[order];h=len(o)//2;node["children"]=(build(o[:h]),build(o[h:]));node["ix"]=None
        return k
    if plan is None:
        roots=[build(np.flatnonzero(q>0)) for _ in (0,) if np.any(q>0)]+[build(np.flatnonzero(q<0)) for _ in (0,) if np.any(q<0)]
    else:
        roots=plan['roots']
        for ix,children in zip(plan['members'],plan['children']):
            mass=q[ix].sum();c=np.einsum("i,ij->j",q[ix]/mass,mid[ix]);u=mid[ix]-c
            support=float(np.max(np.linalg.norm(u,axis=1)+.5*length[ix]+radius[ix]))
            C=np.einsum("i,ij,ik->jk",q[ix]/mass,u,u)+np.einsum("i,ij,ik->jk",q[ix]/mass,d[ix],d[ix])/12
            nodes.append(dict(ix=ix if children is None else None,c=c,Q=mass,R=support,M2=float(np.trace(C)),C=C,parents=set(),min_id=int(sid[ix].min()),children=children,F=np.zeros(3),B=np.zeros((3,3))))
        members=plan['members']
    def exact(i,j):
        nonlocal near_energy,near_count,bound,approx_line_count,adaptive_count
        if len(i)==0:return
        keep=parent[i]!=parent[j];i=i[keep];j=j[keep]
        if len(i)==0:return
        # Resolve well-separated individual line pairs by analytic
        # quadrupole rather than 12x12 quadrature; only small support ratio.
        DR=mid[i]-mid[j];dd=np.linalg.norm(DR,axis=1);sr=.5*(length[i]+length[j])+radius[i]+radius[j]
        rDR=refmid[i]-refmid[j];rdd=np.linalg.norm(rDR,axis=1);rsr=.5*(reflen[i]+reflen[j])+radius[i]+radius[j]
        approx=rsr<.12*rdd*(1-128*np.finfo(float).eps)
        if plan is not None and np.any(approx & (sr>plan.get("max_leaf_opening",.125)*dd)):raise ValueError('frozen leaf multipole separation exhausted')
        if np.any(approx):
            ia=i[approx];ib=j[approx];R=DR[approx];D=dd[approx];support=sr[approx];da=d[ia];db=d[ib]
            ar=np.einsum("ij,ij->i",da,R);br=np.einsum("ij,ij->i",db,R)
            tr=(length[ia]**2+length[ib]**2)/12;cr=(ar[:,None]*da+br[:,None]*db)/12;rCr=(ar**2+br**2)/12
            qq=coefficient*q[ia]*q[ib];quad=.5*qq*(3*rCr/D**5-tr/D**3)
            near_energy+=float(np.sum(qq/D+quad));approx_line_count+=len(ia)
            if approx_line_count>_MAX_APPROX_LINE_PAIRS:raise ValueError("approximate line interaction work budget exceeded")
            bound+=float(np.sum(abs(qq)*tr/(D-support)**3+abs(quad)))
            F=-qq[:,None]*(-R/D[:,None]**3+3*cr/D[:,None]**5-7.5*rCr[:,None]*R/D[:,None]**7+1.5*tr[:,None]*R/D[:,None]**5)
            Bda=qq[:,None]/(12*D[:,None]**5)*(3*ar[:,None]*R-D[:,None]**2*da)
            Bdb=qq[:,None]/(12*D[:,None]**5)*(3*br[:,None]*R-D[:,None]**2*db)
            np.add.at(f,ia,np.stack((.5*F+Bda,.5*F-Bda),axis=1));np.add.at(f,ib,np.stack((-.5*F+Bdb,-.5*F-Bdb),axis=1))
        i=i[~approx];j=j[~approx]
        if not len(i):return
        near_count+=len(i)
        if near_count>_MAX_EXACT_LINE_PAIRS:raise ValueError("exact line interaction work budget exceeded")
        a=seg[i];b=seg[j];rmin=radius[i]+radius[j]
        lowa=a.min(1);higha=a.max(1);lowb=b.min(1);highb=b.max(1)
        pad=24*np.finfo(float).eps*np.max(abs(seg))
        if np.any(pad>1e-4*rmin):raise ValueError("clearance precision")
        gap=np.linalg.norm(np.maximum(np.maximum(lowa-highb,lowb-higha),0.),axis=1)-pad
        leng=np.maximum(length[i],length[j])
        refa=refseg[i];refb=refseg[j]
        refpad=24*np.finfo(float).eps*np.max(abs(refseg))
        rgap=np.linalg.norm(np.maximum(np.maximum(refa.min(1)-refb.max(1),refb.min(1)-refa.max(1)),0.),axis=1)-refpad
        rleng=np.maximum(reflen[i],reflen[j]);far=rgap>np.maximum(.3*(rleng+pad),rmin+pad)
        if plan is not None:
            # Frozen 12/24 rule must remain in validated distance regime.
            # AABB distance can change under rigid rotation, so resolve
            # only potentially invalid cases using exact centerline distance.
            min_required=np.where(rgap>2*(rleng+refpad),2.*(leng+pad),.30*(leng+pad))
            min_required=np.maximum(min_required,rmin+pad)
            for kk in np.flatnonzero(far & (gap<=min_required)):
                if closest(a[kk],b[kk])[0]<=min_required[kk]:raise ValueError('frozen line quadrature separation exhausted')

        qq=coefficient*q[i]*q[j]
        adaptive_count+=int(np.count_nonzero(~far))
        if adaptive_count>_MAX_ADAPTIVE_LINE_PAIRS:raise ValueError("adaptive line quadrature work budget exceeded")
        for k in np.flatnonzero(~far):
            dist,*_=closest(a[k],b[k])
            if dist<rmin[k]-pad:raise ValueError("distinct fiber overlap")
            U,F,_=distribution(a[k],b[k],.5*rmin[k]);near_energy+=qq[k]*U;f[i[k]]+=qq[k]*F[:2];f[j[k]]+=qq[k]*F[2:]
        for order,sel in ((12,far&(rgap>2*(rleng+pad))),(24,far&(rgap<=2*(rleng+pad)))):
            ix=np.flatnonzero(sel)
            if not len(ix):continue
            N,W=_rule(order)
            for st in range(0,len(ix),128):
                k=ix[st:st+128];anchor=a[k,0,None,:];pa=N@(a[k]-anchor);pb=N@(b[k]-anchor);delta=pa[:,:,None,:]-pb[:,None,:,:];rho=np.linalg.norm(delta,axis=-1);fac=qq[k,None,None]*W[None,:,:]
                near_energy+=float(np.sum(fac/rho));ff=(fac/rho**3)[...,None]*delta;np.add.at(f,i[k],N.T@ff.sum(axis=2));np.add.at(f,j[k],-N.T@ff.sum(axis=1))
    count=0
    def flush():
        nonlocal near_i,near_j,count
        if count:exact(np.concatenate(near_i),np.concatenate(near_j));near_i=[];near_j=[];count=0
    def leafpair(a,b,same):
        nonlocal count
        ia=a["ix"];ib=b["ix"]
        if same:k,j=np.tril_indices(len(ia),-1);x=ia[k];y=ia[j]
        else:x=np.repeat(ia,len(ib));y=np.tile(ib,len(ia))
        if len(x):near_i.append(x);near_j.append(y);count+=len(x)
        if count>=8192:flush()
    centers=np.array([x['c'] for x in nodes]);charges=np.array([x['Q'] for x in nodes]);supports=np.array([x['R'] for x in nodes]);cov=np.array([x['C'] for x in nodes]);M2=np.trace(cov,axis1=1,axis2=2)
    accumF=np.zeros((len(nodes),3));accumB=np.zeros((len(nodes),3,3));far_i=[];far_j=[]
    def flush_far():
        nonlocal far_energy,bound,far_pairs,far_i,far_j
        if not far_i:return
        i=np.array(far_i);j=np.array(far_j);R=centers[i]-centers[j];dist=np.linalg.norm(R,axis=1);rad=supports[i]+supports[j]
        if np.any(dist<=0) or (plan is not None and np.any(rad>=plan.get('max_eval_opening',min(.7,1.05*theta))*dist)):raise ValueError('frozen cluster separation exhausted')
        C=cov[i]+cov[j];tr=np.trace(C,axis1=1,axis2=2);CR=np.einsum('nij,nj->ni',C,R);rCr=np.einsum('ni,ni->n',R,CR);qq=coefficient*charges[i]*charges[j]
        H=(3*R[:,:,None]*R[:,None,:]-dist[:,None,None]**2*np.eye(3))/dist[:,None,None]**5
        quad=.5*qq*np.einsum('nij,nij->n',H,C);far_energy+=float(np.sum(qq/dist+quad));far_pairs+=len(i)
        if far_pairs>_MAX_FAR_CLUSTER_PAIRS:raise ValueError('far cluster work budget exceeded')
        F=-qq[:,None]*(-R/dist[:,None]**3+3*CR/dist[:,None]**5-7.5*rCr[:,None]*R/dist[:,None]**7+1.5*tr[:,None]*R/dist[:,None]**5);B=.5*qq[:,None,None]*H
        np.add.at(accumF,i,F);np.add.at(accumF,j,-F);np.add.at(accumB,i,B);np.add.at(accumB,j,B)
        bound+=float(np.sum(abs(qq)*(M2[i]+M2[j])/(dist-rad)**3+abs(quad)))
        far_i=[];far_j=[]
    def eval_far(i,j):
        far_i.append(i);far_j.append(j)
        if len(far_i)>=16384:flush_far()
    def walk(i,j):
        nonlocal visit_count
        visit_count+=1
        if visit_count>_MAX_VISITS:raise ValueError("dual-tree traversal budget exceeded")
        a,b=nodes[i],nodes[j]
        if i==j:
            if a["children"] is None:leaf_records.append((i,j,True));leafpair(a,b,True)
            else:
                c,d=a["children"];walk(c,c);walk(d,d);walk(c,d)
            return
        R=a["c"]-b["c"];dist=float(np.linalg.norm(R));rad=a["R"]+b["R"]
        if dist>0 and rad<theta*dist*(1-128*np.finfo(float).eps) and a["parents"].isdisjoint(b["parents"]):
            far_records.append((i,j));eval_far(i,j);return
        if a["children"] is None and b["children"] is None:
            leaf_records.append((i,j,False));leafpair(a,b,False);return
        tol=128*np.finfo(float).eps*max(a["R"],b["R"],1e-30)
        split_a=(a["R"]>b["R"]+tol or (abs(a["R"]-b["R"])<=tol and a["min_id"]<b["min_id"]))
        if b["children"] is None or (a["children"] is not None and split_a):
            for c in a["children"]:walk(c,j)
        else:
            for c in b["children"]:walk(i,c)
    if plan is None:
        for i in roots:walk(i,i)
        if len(roots)==2:walk(*roots)
    else:
        if len(plan['far'])+len(plan['leaves'])>_MAX_VISITS:raise ValueError('dual-tree traversal budget exceeded')
        for i,j in plan['far']:eval_far(i,j)
        for i,j,same in plan['leaves']:leafpair(nodes[i],nodes[j],same)
    flush();flush_far()
    for j,x in enumerate(nodes):x["F"]+=accumF[j];x["B"]+=accumB[j]
    # Parent-before-child allocation ensures one top-down force scatter.
    for node in nodes:
        if node["children"] is None:
            ix=node["ix"];w=q[ix]/node["Q"];u=mid[ix]-node["c"];B=node["B"]
            fc=w[:,None]*(.5*node["F"]-(u@B.T))
            fd=w[:,None]*(d[ix]@B.T)/6
            f[ix,0]+=fc+fd;f[ix,1]+=fc-fd
        else:
            for c in node["children"]:
                child=nodes[c];w=child["Q"]/node["Q"];child["F"]+=w*(node["F"]-2*node["B"]@(child["c"]-node["c"]));child["B"]+=w*node["B"]
    stats=dict(nodes=len(nodes),far_cluster_pairs=far_pairs,exact_line_pairs=near_count,adaptive_line_pairs=adaptive_count,approximate_line_pairs=approx_line_count,abs_energy_error_bound_J=bound)
    if return_plan:
        if plan is None:plan=dict(q=q.copy(),parent=parent.copy(),radius=radius.copy(),sid=sid.copy(),theta=theta,seg=refseg,roots=roots,members=members,children=[x['children'] for x in nodes],far=far_records,leaves=leaf_records)
        return f,near_energy+far_energy,stats,plan
    return f,near_energy+far_energy,stats
