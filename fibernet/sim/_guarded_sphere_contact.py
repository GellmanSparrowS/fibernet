"""Private provider for checked, opt-in support-split contact quadrature.

The default integrator continues to use its original provider.
Agreement of two Gauss orders is a diagnostic, not an interval enclosure.
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss

from .cohesive_broadphase import _backend, _nearest_mode, _zero_candidates
from .affine_sphere_contact import ContactRefusal

TILE_EDGES = 64
MAX_ACTIVE_EDGES = 256


class _BatchContact:
    def __init__(self,a,b,radii,length,sphere_radius,kappa,work,reach,n,order=16,*,edge_work=None,record_cohesive_force=False):
        self.a,self.b,self.r,self.length,self.k,self.w,self.reach,self.n=(
            a,b,radii+sphere_radius,length,kappa,work,reach,n)
        self.edge_work=edge_work
        self.record_cohesive_force=record_cohesive_force
        x,w=leggauss(order)
        self.xi=(1+x)/2
        self.wi=w/2

    def evaluate(self, xyz, center, intact):
        p=xyz[self.a]; v=xyz[self.b]-p
        c=center-p
        # Removed edges are not contact surfaces; avoid division by a collapsed remnant.
        l2=np.where(intact,np.einsum('ij,ij->i',v,v),1.)
        where=np.einsum('ij,ij->i',v,c)/l2
        hp=c-where[:,None]*v
        perp2=np.einsum('ij,ij->i',hp,hp)
        near=c-np.clip(where,0.,1.)[:,None]*v
        q2=np.einsum('ij,ij->i',near,near)
        reach=self.reach if self.w else 0.
        if self.edge_work is not None:
            reach=np.where(self.edge_work>0.,self.reach,0.)
        mask=np.flatnonzero(intact & (q2<(self.r+reach)**2))
        if not np.array_equal(mask, np.flatnonzero(intact)):
            raise FloatingPointError("active set changed inside quadrature")
        h,den,r,h2=where[mask],l2[mask],self.r[mask],perp2[mask]
        if np.any(q2[mask]<(r/2)**2):
            raise FloatingPointError("unresolved deep overlap")
        d0=np.sqrt(np.maximum(0.,(r*r-h2)/den))
        if self.edge_work is not None:
            reach=reach[mask]
        d1=np.sqrt(np.maximum(0.,((r+reach)**2-h2)/den))
        roots=np.sort(np.clip(np.c_[h*0,h-d1,h-d0,h,h+d0,h+d1,h*0+1],0.,1.),axis=1)
        lo=roots[:,:-1]; step=np.diff(roots,axis=1)
        if ((step > 0.) & (step < 128*np.finfo(float).eps)).any():
            raise FloatingPointError("quadrature split is not sufficiently resolved")
        s=lo[:,:,None]+step[:,:,None]*self.xi
        weight=step[:,:,None]*self.wi*self.length[mask,None,None]
        dx=c[mask,None,None,:]-s[:,:,:,None]*v[mask,None,None,:]
        dist=np.linalg.norm(dx,axis=3)
        gap=dist-r[:,None,None]
        pen=np.maximum(0.,-gap)
        energy=.5*self.k*pen**2
        pull=self.k*pen
        edge_work = self.w if self.edge_work is None else self.edge_work[mask,None,None]
        cohesive_pull=None
        if (self.w if self.edge_work is None else np.any(edge_work)):
            u=np.clip(gap/self.reach,0.,1.)
            energy-=edge_work*(1-u)**3*(1+3*u+6*u*u)
            attraction=30*edge_work/self.reach*u*u*(1-u)**2
            pull-=attraction
            if self.record_cohesive_force:
                cohesive_pull=-attraction
        force=(pull*weight/dist)[:,:,:,None]*dx
        ai,bi=self.a[mask],self.b[mask]
        f0=-np.sum(force*(1-s)[:,:,:,None],axis=(1,2))
        f1=-np.sum(force*s[:,:,:,None],axis=(1,2))
        nodal=np.stack([np.bincount(ai,weights=f0[:,k],minlength=self.n)+
                        np.bincount(bi,weights=f1[:,k],minlength=self.n) for k in range(3)],axis=1)
        edge_energy=np.sum(energy*weight,axis=(1,2))
        result=float(np.sum(edge_energy)),-np.sum(nodal,axis=0),nodal,(edge_energy,f0,f1)
        if not self.record_cohesive_force:
            return result
        cohesive_edge=np.zeros_like(f0) if cohesive_pull is None else np.sum(
            (cohesive_pull*weight/dist)[:,:,:,None]*dx,axis=(1,2))
        return (*result,cohesive_edge)


class GuardedContact:
    def __init__(self,native,ids,a,b,r,L,sphere,k,w,ell,*,edge_work=None,record_cohesive_force=False):
        self.native=native;self.ids=ids
        self.a,self.b,self.r,self.L=a,b,r,L
        self.sphere,self.ell,self.w=sphere,ell,w
        self.coated=None if edge_work is None else edge_work>0.
        self.record_cohesive_force=record_cohesive_force
        self.last_cohesive_force=None
        common=dict(edge_work=edge_work,record_cohesive_force=record_cohesive_force)
        self.fast=_BatchContact(a,b,r,L,sphere,k,w,ell,len(ids),12,**common)
        self.estimate=_BatchContact(a,b,r,L,sphere,k,w,ell,len(ids),20,**common)
        work_domain=(1e-12<=w<=1e-2 if edge_work is None else
                     self.coated.any() and (edge_work[self.coated]>=1e-12).all() and
                     (edge_work[self.coated]<=1e-2).all())
        # The opt-in paired check and native fallback still apply at every state.
        self.static=bool(work_domain and 1e-8<=k<=3e6 and .0002<=sphere<=.003 and
            (r>=.000018).all() and (r<=.00018).all() and
            (L>=.0001).all() and (L<=.02).all() and
            (ell/(sphere+r)>=.03).all() and (ell/(sphere+r)<=.5).all())
        self.routes={}
    def _resting_prefix_steps(self,xyz,center,step,max_steps,gap):
        """Conservative prefix with no attractive or repulsive support."""
        if not self.static or self.coated is not None or max_steps<32:
            return 0
        step_norm=float(np.linalg.norm(step))
        if not 0.<step_norm or gap<=self.ell:
            return 0
        max_steps=min(max_steps,int(min(max_steps,(gap-self.ell)/step_norm))-1)
        try:
            np_,interval=_backend()
            interval._assert_ieee_platform()
            if not _nearest_mode(np_):
                return 0
            while max_steps>=32:
                # Bound the distance traveled including repeated-binary64
                # addition. Interval evaluation enlarges support outwards.
                movement=float(np.nextafter(max_steps*step_norm + 2e-13*max_steps,np.inf))
                if movement+self.sphere < .01 and np.max(abs(center))+movement<.25:
                    zero,_=_zero_candidates(np_,interval,xyz[self.a],xyz[self.b],
                                            center,float(np.nextafter(self.sphere+movement,np.inf)),self.r,self.ell)
                    if zero.all():
                        return max_steps
                max_steps//=2
        except (ArithmeticError,ImportError,ContactRefusal):
            return 0
        return 0

    def fallback(self,xyz,c,reason):
        self.routes['native:'+reason]=self.routes.get('native:'+reason,0)+1
        b=self.native.evaluate(dict(zip(self.ids,xyz)),c)
        if self.record_cohesive_force:
            self.last_cohesive_force=b.cohesive_sphere_force
        return b.energy,np.asarray(b.sphere_force),np.asarray([b.node_forces[i] for i in self.ids])
    def evaluate(self,xyz,c):
        if not self.static or not np.isfinite(xyz).all() or not np.isfinite(c).all() or np.max(abs(xyz))>.25 or np.max(abs(c))>.25:
            return self.fallback(xyz,c,'static-domain')
        try:
            np_,interval=_backend()
            interval._assert_ieee_platform()
        except (ImportError, ArithmeticError, ContactRefusal):
            return self.fallback(xyz,c,'arithmetic')
        if not _nearest_mode(np_):
            return self.fallback(xyz,c,'arithmetic')
        A,B=xyz[self.a],xyz[self.b]
        try:
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                if self.coated is None:
                    proven,_=_zero_candidates(np_,interval,A,B,c,self.sphere,self.r,self.ell)
                else:
                    # Dry fibers have no attractive tail; use the affine
                    # provider's outward-rounded repulsive support proof.
                    coated=self.coated
                    proven=np.zeros(len(A),dtype=bool)
                    proven[coated],_=_zero_candidates(
                        np_,interval,A[coated],B[coated],c,self.sphere,self.r[coated],self.ell)
                    proven[~coated]=interval._geometry(
                        A[~coated],B[~coated],c,self.sphere,self.r[~coated])[0]
        except (ArithmeticError, ContactRefusal):
            return self.fallback(xyz,c,'arithmetic')
        active=~proven
        count=np.count_nonzero(active)
        if not count:
            self.routes['proven-zero']=self.routes.get('proven-zero',0)+1
            if self.record_cohesive_force:
                self.last_cohesive_force=(0.,0.,0.)
            return 0.,np.zeros(3),np.zeros_like(xyz)
        if count>MAX_ACTIVE_EDGES:
            return self.fallback(xyz,c,'active-budget')
        a,b=A[active],B[active]
        v,m=b-a,c-a
        vv=np.einsum('ij,ij->i',v,v)
        rho=self.sphere+self.r[active]
        scale=np.maximum.reduce((np.max(abs(v),axis=1),np.max(abs(m),axis=1),rho))
        if (np.sqrt(vv)/self.L[active]<.67).any() or (np.sqrt(vv)/self.L[active]>1.24).any() or \
           any(64*math.ulp(float(z))>self.ell*1e-11 for z in scale):
            return self.fallback(xyz,c,'length-or-conditioning')
        t=np.einsum('ij,ij->i',v,m)/vv
        dist=np.linalg.norm(m-np.clip(t,0.,1.)[:,None]*v,axis=1)
        numerical_margin=128*np.spacing(max(float(np.max(abs(xyz))),float(np.max(abs(c))),float(rho.max())))
        # Outside the segment the infinite-line closest point need not be
        # above the half-radius floor; only the finite interval is integrated.
        # Keep a bounded projection for reliable subtraction.
        if (dist<.55*rho).any() or (abs(t)>32.).any():
            return self.fallback(xyz,c,'geometry')
        # A zero not proven by the existing provider never enters a zero path.
        reach=self.ell if self.coated is None else np.where(self.coated[active],self.ell,0.)
        if (dist>=rho+reach-numerical_margin).any() or (abs(dist-rho)<=numerical_margin).any():
            return self.fallback(xyz,c,'boundary')
        indices=np.flatnonzero(active)
        low=[]; high=[]
        cohesive_low=[]; cohesive_high=[]
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                for start in range(0,count,TILE_EDGES):
                    if count<=TILE_EDGES:
                        mask=active
                    else:
                        mask=np.zeros_like(active)
                        mask[indices[start:start+TILE_EDGES]]=True
                    first=self.fast.evaluate(xyz,c,mask)
                    second=self.estimate.evaluate(xyz,c,mask)
                    if not self._agrees(first, second):
                        raise FloatingPointError("Gauss results disagree in a tile")
                    low.append(first[:3]); high.append(second[:3])
                    if self.record_cohesive_force:
                        cohesive_low.append(first[4])
                        cohesive_high.append(second[4])
        except FloatingPointError:
            return self.fallback(xyz,c,'quadrature')
        if len(low)==1:
            result=low[0]
            route='guarded-gauss'
        else:
            result=self._merge_tiles(low)
            if not self._agrees(result,self._merge_tiles(high)):
                return self.fallback(xyz,c,'quadrature')
            route='guarded-gauss-tiled'
        if self.record_cohesive_force:
            clo=np.sum(np.concatenate(cohesive_low),axis=0)
            chi=np.sum(np.concatenate(cohesive_high),axis=0)
            if not self._agrees((0.,clo,np.zeros(3)),(0.,chi,np.zeros(3))):
                return self.fallback(xyz,c,'cohesive-force')
            self.last_cohesive_force=clo
        self.routes[route]=self.routes.get(route,0)+1
        return result

    @staticmethod
    def _merge_tiles(rows):
        energy=math.fsum(t[0] for t in rows)
        nodes=np.add.reduce([t[2] for t in rows],axis=0)
        return energy,-np.sum(nodes,axis=0),nodes

    @staticmethod
    def _agrees(first, second):
        checks=[(first[i],second[i],floor) for i,floor in enumerate((1e-19,1e-14,1e-14))]
        if len(first)>3:
            checks.extend((first[3][i],second[3][i],floor)
                          for i,floor in enumerate((1e-19,1e-14,1e-14)))
        if len(first)>4:
            checks.append((first[4],second[4],1e-14))
        # Check each tile's contact and endpoint terms, plus the combined
        # iterate. Cancellation across tiles cannot make a tile pass.
        return all(np.isfinite(x).all() and np.isfinite(y).all()
                   and np.all(abs(x-y)<=floor+1e-9*np.maximum(abs(x),abs(y)))
                   for x,y,floor in checks)
