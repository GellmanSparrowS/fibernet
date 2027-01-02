"""Bounded sparse diagonal-capacitance passive charge interval.
Explicit stable edge rows, bounded moderate normalized interval/rates.
Augmented exponential retains tiny charge increments, direct power integral
retains tiny heat. Not a general mutual-capacitance model."""
import numpy as np
from fractions import Fraction
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from scipy.sparse.csgraph import connected_components


class _ComponentRangeError(ValueError):
    def __init__(self, labels, bad_labels):
        super().__init__("unresolved component dynamic range")
        self.labels = labels
        self.bad_labels = bad_labels

def _voltage_difference(V,ainv,q,i,j):
 """Resolve cancellation of different binary64 operands near equal voltage.
 Fast identical operands retain exact zero; rare heterogeneous near ties are
 checked using exact binary rational arithmetic, independent of longdouble."""
 d=V[i]-V[j]
 equal=ainv[i]==ainv[j]
 # For identical inverse capacitance, take the charge difference first so
 # a shared multiplication rounding error cannot erase the potential jump.
 d[equal]=ainv[i[equal]]*(q[i[equal]]-q[j[equal]])
 if np.any(equal&(q[i]!=q[j])&(d==0)):raise ValueError("unresolved equal-capacitance voltage difference")
 near=(abs(d)<=1e-7*np.maximum(abs(V[i]),abs(V[j]))) & ~equal
 rows=np.flatnonzero(near)
 if len(rows)>100_000:raise ValueError("unresolved near-equipotential difference budget")
 for k in rows:
  a=int(i[k]);b=int(j[k])
  v=Fraction(float(ainv[a]))*Fraction(float(q[a]))-Fraction(float(ainv[b]))*Fraction(float(q[b]))
  z=float(v)
  if not np.isfinite(z) or (v and (z==0 or abs(z)<np.finfo(float).tiny)):
   raise ValueError("unresolved near-equipotential difference")
  d[k]=z
 return d

def advance(q,ainv,edges,g,ground,dt,order=12):
 q=np.asarray(q);ainv=np.asarray(ainv);edges=np.asarray(edges);g=np.asarray(g);ground=np.asarray(ground)
 n=q.size
 if q.dtype!=np.float64 or ainv.dtype!=np.float64 or g.dtype!=np.float64 or ground.dtype!=np.float64 or edges.dtype.kind not in 'iu' or q.shape!=(n,) or ainv.shape!=(n,) or ground.shape!=(n,) or g.ndim!=1 or edges.shape!=(len(g),2) or not all(np.isfinite(x).all() for x in (q,ainv,g,ground)) or np.any(ainv<=0) or np.any(g<=0) or np.any(ground<0) or not np.isfinite(dt) or dt<0 or np.any(edges<0) or np.any(edges>=n) or np.any(edges[:,0]>=edges[:,1]):raise ValueError('validated bounded sparse diagonal inputs')
 if not n or n>2_000_000 or len(g)>6_000_000:raise ValueError('private bounded node inventory')
 if len(edges)>1 and np.any((edges[1:,0]<edges[:-1,0])|((edges[1:,0]==edges[:-1,0])&(edges[1:,1]<=edges[:-1,1]))):raise ValueError('strict sorted unique physical branch rows')
 if not dt:return q.copy(),0.,dict(energy_rel=0.,charge_rel=0.,quadrature_rel=0.)
 i,j=edges.T;a=np.sqrt(ainv);V0=ainv*q
 if not np.isfinite(V0).all() or np.any((q!=0)&(V0==0)):raise ValueError('unresolved voltage')
 dv=_voltage_difference(V0,ainv,q,i,j);flux=g*dv;ground0=ground*V0
 if np.any((dv!=0)&(flux==0)) or np.any((ground>0)&(V0!=0)&(ground0==0)):raise ValueError('unresolved physical branch flux')
 raw_rate=np.bincount(i,flux,minlength=n)-np.bincount(j,flux,minlength=n)+ground0
 gross_rate=np.bincount(i,abs(flux),minlength=n)+np.bincount(j,abs(flux),minlength=n)+abs(ground0)
 # Independent local source resolution: exact arithmetic for severe signed
 # cancellation. Reject a small nonzero net source against its gross scale.
 near_nodes=np.flatnonzero((gross_rate>0)&(abs(raw_rate)<1e-12*gross_rate))
 if len(near_nodes):
  endpoints=np.r_[i,j];order0=np.argsort(endpoints,kind="stable");offsets=np.r_[0,np.cumsum(np.bincount(endpoints,minlength=n))]
  degree=np.diff(offsets);fast=np.zeros(len(near_nodes),bool)
  # Common regular-grid/chain exact cancellation: with the same C and g,
  # each charge subtraction is exact by Sterbenz (or zero operand), and
  # the resulting signed differences pair off exactly. Vectorize this path.
  for deg in np.unique(degree[near_nodes]):
   if deg<2 or deg%2 or deg>16:continue
   ix=np.flatnonzero((degree[near_nodes]==deg)&(ground[near_nodes]==0));nd=near_nodes[ix]
   if not len(nd):continue
   raw=order0[offsets[nd,None]+np.arange(deg)]
   er=raw%len(i);neigh=np.where(raw<len(i),j[er],i[er])
   q0=q[nd,None];q1=q[neigh]
   same_a=np.all(ainv[nd,None]==ainv[neigh],axis=1);same_g=np.all(g[er]==g[er[:,:1]],axis=1)
   exact=(q0==0)|(q1==0)|((np.signbit(q0)==np.signbit(q1))&(abs(q0)>=.5*abs(q1))&(abs(q1)>=.5*abs(q0)))
   dif=np.sort(q0-q1,axis=1)
   done=same_a&same_g&np.all(exact,axis=1)&np.all(dif==-dif[:,::-1],axis=1)
   fast[ix[done]]=True;raw_rate[nd[done]]=0.
  near_nodes=near_nodes[~fast]
  if len(near_nodes)>100_000:raise ValueError("unresolved local cancellation budget")
  for nd in near_nodes:
   total=Fraction(float(ground[nd]))*Fraction(float(ainv[nd]))*Fraction(float(q[nd]))
   for raw in order0[offsets[nd]:offsets[nd+1]]:
    k=int(raw)%len(i);a0=int(i[k]);b0=int(j[k])
    dv0=Fraction(float(ainv[a0]))*Fraction(float(q[a0]))-Fraction(float(ainv[b0]))*Fraction(float(q[b0]))
    f0=Fraction(float(g[k]))*dv0
    total+=f0 if raw<len(i) else -f0
   val=float(total)
   if total and (not np.isfinite(val) or abs(val)<1e-12*gross_rate[nd]):
    raise ValueError("unresolved local signed charge cancellation")
   raw_rate[nd]=val
 rhs=-raw_rate*a
 bp0=flux*dv;gp0=ground0*V0
 if np.any((flux!=0)&(dv!=0)&(bp0==0)) or np.any((ground0!=0)&(V0!=0)&(gp0==0)):raise ValueError('unresolved local power')
 p0=float(np.sum(bp0,dtype=np.longdouble)+np.sum(gp0,dtype=np.longdouble))
 if not np.isfinite(p0) or not np.isfinite(rhs).all():raise ValueError('unresolved power or rate')
 if p0==0 and not np.any(rhs) and not np.any(dv) and not np.any((ground>0)&(V0!=0)):return q.copy(),0.,dict(energy_rel=0.,charge_rel=0.,quadrature_rel=0.)
 if p0<=0 or not np.any(rhs):raise ValueError('unresolved passive flux')
 rates=np.r_[g*ainv[i],g*ainv[j],ground[ground>0]*ainv[ground>0]]
 if not len(rates) or not np.isfinite(rates).all() or rates.min()<=0 or rates.max()/rates.min()>1e12:raise ValueError('unresolved relative rates')
 if dt*rates.min()<np.finfo(float).tiny:raise ValueError('interval below resolved range')
 L=sparse.coo_matrix((np.r_[g,g,-g,-g,ground],(np.r_[i,j,i,j,np.arange(n)],np.r_[i,j,j,i,np.arange(n)])),shape=(n,n)).tocsr()
 B=sparse.coo_matrix((np.r_[g,g],(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr()
 count,labels=connected_components(B,directed=False)
 # Within each electrically connected component, very large dynamic-range
 # contrast can hide local modes in a globally accurate energy solve.
 # Bound the nonzero physical edge/ground voltage and source scales.
 def guard_component_scale(values,groups):
  positive=values>0;hi=np.zeros(count);lo=np.full(count,np.inf)
  np.maximum.at(hi,groups[positive],values[positive]);np.minimum.at(lo,groups[positive],values[positive])
  bad=np.flatnonzero((hi>0)&(hi>1e8*lo))
  if len(bad):raise _ComponentRangeError(labels,bad)
 guard_component_scale(np.r_[abs(dv),abs(V0[ground>0])],np.r_[labels[i],labels[ground>0]])
 # Exact local source cancellation is checked above; no arbitrary source-amplitude spread cap.
 p0_group=np.bincount(labels[i],bp0,minlength=count)+np.bincount(labels,gp0,minlength=count)
 grounded=np.bincount(labels,(ground>0).astype(float),minlength=count)>0
 first=np.full(count,n,dtype=np.int64);np.minimum.at(first,labels,np.arange(n))
 refnode=first[labels];relative_voltage=V0.copy()
 floating=np.flatnonzero(~grounded[labels])
 relative_voltage[floating]=_voltage_difference(V0,ainv,q,floating,refnode[floating])
 D=sparse.diags(a);H=(D@L@D).tocsr()
 Hdt=H*dt;rate=float(np.max(np.asarray(abs(Hdt).sum(1))))
 if not np.isfinite(rate) or rate>50:raise ValueError('private bounded interval; explicit subdivision required')
 change=rhs*dt
 if np.any((rhs!=0)&(change==0)) or not np.isfinite(change).all():raise ValueError('unresolved scaled increment')
 # Scale the augmented source column to avoid an artificial O(N)
 # one-norm stiffness estimate while leaving the physical increment identical.
 kick=max(1.,float(np.sum(abs(change),dtype=np.longdouble)))
 if not np.isfinite(kick):raise ValueError('unresolved augmentation scale')
 normalized=change/kick;nonzero=change!=0
 if (np.any(abs(normalized[nonzero])<np.finfo(float).tiny)
         or np.any(abs(normalized[nonzero]*kick/change[nonzero]-1)>16*np.finfo(float).eps)):
  raise ValueError('unresolved augmentation source scaling')
 Aug=sparse.bmat([[-Hdt,sparse.csr_matrix(normalized[:,None])],[None,sparse.csr_matrix((1,1))]],format='csr')
 seed=np.zeros(n+1);seed[-1]=kick;trace=-float(Hdt.diagonal().sum())
 def delta(t):
  x=expm_multiply(t*Aug,seed,traceA=t*trace)
  if not np.isfinite(x).all() or abs(x[-1]-kick)>1e-12*kick:raise ValueError('unresolved augmented exponential')
  return x[:-1]
 d=delta(1.);dq=d/a;end=q+dq
 if not np.isfinite(end).all() or np.any((d!=0)&(dq==0)):raise ValueError('unresolved charge increment')
 local_scale=np.maximum(abs(q),abs(dq))
 if np.any((q!=0)&(dq!=0)&(abs(end)<64*np.finfo(float).eps*local_scale)):
  raise ValueError('unresolved local charge cancellation at output')
 group_abs_increment=np.bincount(labels,abs(dq),minlength=count)
 if np.any((p0_group>0)&(group_abs_increment==0)):raise ValueError('unresolved active component increment')
 def integral(k):
  ts,ws=np.polynomial.legendre.leggauss(k);group_heat=np.zeros(count);group_leak=np.zeros(count)
  for t,w in zip(.5*(ts+1),.5*ws):
   inc=a*delta(t);ed=dv+inc[i]-inc[j];v=V0+inc
   bf=g*ed;gf=ground*v;bp=bf*ed;gp=gf*v
   if (not np.isfinite(bp).all() or not np.isfinite(gp).all()
       or np.any((ed!=0)&((bf==0)|(bp==0)))
       or np.any((ground>0)&(v!=0)&((gf==0)|(gp==0)))):
    raise ValueError('unresolved local transient branch power')
   group_heat+=w*dt*(np.bincount(labels[i],bp,minlength=count)+np.bincount(labels,gp,minlength=count))
   group_leak+=w*dt*np.bincount(labels,gf,minlength=count)
  return group_heat,group_leak
 heat_groups,_=integral(order);heat2_groups,group_leak=integral(2*order)
 heat=float(np.sum(heat_groups,dtype=np.longdouble));heat2=float(np.sum(heat2_groups,dtype=np.longdouble));leak2=float(np.sum(group_leak,dtype=np.longdouble))
 if (not np.isfinite([heat,heat2,leak2]).all() or heat2<=0
         or np.any((p0_group>0)&(heat2_groups<=0))):
  raise ValueError('unresolved component heat')
 qerr=abs(heat2-heat)/heat2
 active_heat=heat2_groups>0
 local_quad=np.divide(abs(heat2_groups-heat_groups),heat2_groups,out=np.zeros(count),where=active_heat)
 # A constant reference potential can be subtracted only on a floating
 # component because its net charge is conserved. This avoids cancellation
 # of the energy difference for a nearly stationary floating network.
 terms=relative_voltage*dq+.5*ainv*dq*dq
 Eg=-np.bincount(labels,terms,minlength=count);Echange=float(np.sum(Eg,dtype=np.longdouble))
 err=abs(Echange-heat2)/heat2
 local_energy=np.divide(abs(Eg-heat2_groups),heat2_groups,out=np.zeros(count),where=active_heat)
 if (not np.isfinite(local_energy).all() or qerr>1e-8 or err>1e-8
     or np.max(local_quad,initial=0.)>1e-8 or np.max(local_energy,initial=0.)>1e-8
     or np.any((~active_heat)&((Eg!=0)|(heat_groups!=0)))):
  raise ValueError('unresolved component passive energy ledger')
 charge_err=abs(float(np.sum(dq,dtype=np.longdouble))+leak2)/max(float(np.sum(abs(dq),dtype=np.longdouble)),abs(leak2),1e-300)
 group_change=np.bincount(labels,dq,minlength=count);group_scale=np.bincount(labels,abs(dq),minlength=count)
 norm=np.maximum(group_scale,abs(group_leak));res=abs(group_change+group_leak)
 group_rel=float(np.max(np.divide(res,norm,out=np.zeros_like(res),where=norm>0),initial=0.))
 if charge_err>1e-8 or group_rel>1e-8 or np.any((norm==0)&(res!=0)):raise ValueError('unresolved component charge ledger')
 return end,heat2,dict(energy_rel=err,charge_rel=charge_err,component_charge_rel=group_rel,component_energy_rel=float(np.max(local_energy,initial=0.)),quadrature_rel=qerr,max_normalized_row_rate=rate)



def advance_with_small_component_fallback(q, inverse, edges, conductance, ground, duration):
    """Preserve the sparse path and resolve only bounded difficult components."""
    try:
        return advance(q, inverse, edges, conductance, ground, duration)
    except _ComponentRangeError as issue:
        labels, bad = issue.labels, issue.bad_labels
    # The exception (and its full-network traceback frame) is no longer live.
    from math import fsum
    from ._sparse_charge_small_component import (advance_component, _MAX_ROWS, _MAX_COMPONENTS,
                                                  _MAX_COMPONENT_WORK)

    counts = np.bincount(labels)
    if (len(bad) > _MAX_COMPONENTS or np.any(counts[bad] > _MAX_ROWS)
            or int(np.sum(counts[bad] ** 2)) > _MAX_COMPONENT_WORK):
        raise ValueError("unresolved component dynamic range outside small fallback")
    bad_mask = np.zeros(len(counts), dtype=bool)
    bad_mask[bad] = True
    affected = bad_mask[labels]
    edge_bad = affected[edges[:, 0]]
    good = np.flatnonzero(~affected)
    out = q.copy()
    heat = []
    diagnostics = []
    if len(good):
        remap = np.full(len(q), -1, dtype=np.int64)
        remap[good] = np.arange(len(good), dtype=np.int64)
        good_edges = remap[edges[~edge_bad]]
        y, h, d = advance(q[good], inverse[good], good_edges,
                          conductance[~edge_bad], ground[good], duration)
        out[good] = y
        heat.append(h)
        diagnostics.append(d)
    be, bg = edges[edge_bad], conductance[edge_bad]
    bl = labels[be[:, 0]]
    for label in bad:
        rows = np.flatnonzero(labels == label)
        selected = bl == label
        local = np.searchsorted(rows, be[selected])
        matrix = np.zeros((len(rows), len(rows)), dtype=np.float64)
        matrix[local[:, 0], local[:, 1]] = bg[selected]
        matrix[local[:, 1], local[:, 0]] = bg[selected]
        y, h, d = advance_component(q[rows], inverse[rows], matrix,
                                    ground[rows], duration)
        out[rows] = y
        heat.append(h)
        diagnostics.append(d)
    try:
        total = fsum(heat)
    except (OverflowError, ValueError) as error:
        raise ValueError("unresolved aggregate component heat") from error
    if not np.isfinite(total):
        raise ValueError("unresolved aggregate component heat")
    return out, total, {
        "small_component_count": len(bad),
        "energy_rel": max(max(d["energy_rel"], d.get("component_energy_rel", 0.)) for d in diagnostics),
        "charge_rel": max(max(d["charge_rel"], d.get("component_charge_rel", 0.)) for d in diagnostics),
        "quadrature_rel": max(d["quadrature_rel"] for d in diagnostics),
    }
