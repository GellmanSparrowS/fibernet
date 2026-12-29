# SPDX-License-Identifier: MIT
"""Shared straight periodic screw discretization and stress-free reference response."""
import numpy as np
from scipy.spatial.transform import Rotation
from ._ge_frame_common import frame
from .sections import _rectangular_axes
from ._ge_compatible_tangent import _xi
from ._ge_periodic_tangent import condensed_tangent
from ._ge_periodic_input import VOIGT

_VECTORIZED_REFERENCE_MIN_EDGES=16000

def _edge_energy_components(edge_ids,subdivisions,modes,total):
    """Aggregate the same discrete elastic potential by stable edge ID."""
    modes=np.asarray(modes)
    if (modes.shape!=(len(edge_ids)*subdivisions,6) or not np.isfinite(modes).all()
            or np.any(modes<0) or not np.isfinite(total) or total<0):
        raise ValueError("unresolved periodic section energy components")
    v=modes.reshape(len(edge_ids),subdivisions,6).sum(axis=1)
    components=np.column_stack((v[:,0],v[:,1]+v[:,2],v[:,3],v[:,4]+v[:,5]))
    if abs(float(components.sum())-total)>1e-7*max(total,1e-30):
        raise ValueError("periodic section energy components disagree with total")
    return {eid:values for eid,values in zip(edge_ids,components)}


class _ReferenceCell:
    def __init__(self, data, *, max_coordinates=6150,shear_formulation="screw",_segment_counts=None):
        if not isinstance(shear_formulation,str) or shear_formulation not in ("screw","timoshenko_consistent"):
            raise ValueError("unsupported compatible shear formulation")
        self.shear_formulation=shear_formulation
        sub,steps=data.subdivisions,data.load_steps
        eps,C,volume=data.strain,data.cell,data.volume
        rectangles,ids=data.rectangles,data.node_ids
        edge_ids,e,sh,p=data.edge_ids,data.edge_rows,data.shifts,data.positions
        exact,L,represented=data.exact_deltas,data.lengths,data.represented_deltas
        props=data.properties
        self.data=data;self.eps=eps;self.C=C;self.volume=volume;self.p=p
        self.ids=ids;self.sh=sh;self.edge_ids=edge_ids;self.e=e
        self.sub=sub;self.steps=steps;self.L=L;self.represented=represented
        self._variable_segments=_segment_counts is not None
        if self._variable_segments:
            if type(max_coordinates) is not int or not 1<=max_coordinates<=600000:
                raise ValueError("compatible coordinate budget")
            if np.ma.isMaskedArray(_segment_counts):
                raise ValueError("masked periodic segment counts")
            counts=np.asarray(_segment_counts)
            if (counts.shape!=(len(edge_ids),) or not np.issubdtype(counts.dtype,np.integer)
                    or np.any(counts<1) or np.any(counts>8)):
                raise ValueError("one bounded integer segment count per original edge")
            counts=counts.astype(np.int32,copy=True)
            segments=int(counts.sum(dtype=np.int64))
            coords=6*(len(ids)+segments-len(edge_ids))-3
            if segments>165000 or not 0<coords<=max_coordinates:
                raise ValueError("variable periodic segment or coordinate budget")
            self._segment_counts=np.frombuffer(counts.tobytes(),dtype=np.int32)
            self._segment_offsets=np.r_[0,np.cumsum(counts,dtype=np.int64)]
        else:
            counts=None
        ls=float(np.median(L))
        fs=float(np.median([s["E"]*np.sqrt(s["A"]*min(s["Iy"],s["Iz"]))/ell for s,ell in zip(props,L)]))
        energy_ref=ls*fs
        if not np.isfinite([ls,fs,energy_ref]).all() or min(ls,fs,energy_ref)<=0 or np.max(abs(p))/ls>1e6 or np.max(abs(sh@C.T))/ls>1e6:
            raise ValueError("bounded normalized geometry")
        self.ls=ls;self.fs=fs;self.energy_ref=energy_ref
        if not rectangles and len(edge_ids)>=_VECTORIZED_REFERENCE_MIN_EDGES:
            self._initialize_circular(data,ls,energy_ref,max_coordinates,counts)
            return
        refp=[];refR=[];pairs=[];chains=[];own=[];d=[];R=[];K=[];groups=len(ids)
        for k,(i,j) in enumerate(e):
            nsub=int(counts[k]) if counts is not None else sub
            delta=represented[k]
            ell=np.linalg.norm(delta)/nsub
            # Same mechanical local axes; no Euler chart required.
            section=rectangles.get(edge_ids[k])
            basis=_rectangular_axes(delta,section) if section is not None else frame(delta)[0]
            prop=props[k];A,Iy,Iz,J,E,G=(prop[name] for name in ("A","Iy","Iz","J","E","G"))
            kappa=5/6 if section is not None else .9
            # Translation coordinates are scaled by ls; rotations are not.
            S=kappa*G*A
            if shear_formulation=="timoshenko_consistent":
                # Exact two-node linear Timoshenko reference stiffness:
                # mean transverse shear compliance + span bending compliance.
                # The finite screw extension is an assumed-shear model, not
                # an exact finite-deformation Timoshenko constitutive law.
                sy=1/(1/S+ell*ell/(12*E*Iz))
                sz=1/(1/S+ell*ell/(12*E*Iy))
            else:
                sy=sz=S
            diag=np.array([E*A,sy,sz,G*J,E*Iy,E*Iz])
            diag*=np.array([ls,ls,ls,1.,1.,1.])**2/(energy_ref*ell)
            if not np.isfinite(diag).all() or np.any((diag<1e-12)|(diag>1e12)):
                raise ValueError("normalized section stiffness outside supported range")
            chain=np.r_[i,np.arange(groups,groups+nsub-1),j].astype(int);groups+=nsub-1
            # Keep per-edge native stations (image copies are distinct geometry).
            first=len(refp)
            refp.extend((p[i]+np.linspace(0,1,nsub+1)[:,None]*delta)/ls)
            refR.extend([basis]*(nsub+1));own.extend(chain)
            a=np.arange(first,first+nsub);pairs.extend(zip(a,a+1));chains.append(np.arange(first,first+nsub+1))
            d.extend([delta/(ls*nsub)]*nsub);R.extend([basis]*nsub);K.extend([diag]*nsub)
        self.d=np.array(d);self.R=np.array(R);self.K=np.array(K)
        self.refp=np.array(refp);self.refR=np.array(refR);self.pairs=np.array(pairs)
        self.chains=chains;self.owner=np.array(own);self.groups=groups
        representatives={}
        for idx,group in enumerate(self.owner):representatives.setdefault(int(group),idx)
        self.representatives=np.array([representatives[int(group)] for group in self.owner])
        self.start=np.array([c[0] for c in self.chains]);self.end=np.array([c[-1] for c in self.chains])
        self.n=6*groups-3
        if type(max_coordinates) is not int or not 1<=max_coordinates<=600000 or not 0<self.n<=max_coordinates:raise ValueError("compatible coordinate budget")
        self.indices=(6*self.owner[self.pairs][:,:,None]+np.arange(6)).reshape(len(pairs),12)-3
        self.mask=self.indices>=0
    def _initialize_circular(self,data,ls,energy_ref,max_coordinates,counts):
        """Vectorized circular reference station inventory and section data."""
        n=len(data.edge_ids);original_groups=len(data.node_ids);e=data.edge_rows
        counts=np.full(n,data.subdivisions,dtype=np.int64) if counts is None else counts.astype(np.int64,copy=False)
        total=int(counts.sum(dtype=np.int64));groups=original_groups+total-n
        self.n=6*groups-3
        if type(max_coordinates) is not int or not 1<=max_coordinates<=600000 or not 0<self.n<=max_coordinates:
            raise ValueError("compatible coordinate budget")
        delta=data.represented_deltas
        length=np.linalg.norm(delta,axis=1);ell=length/counts
        if not np.isfinite(ell).all() or np.any(ell<=0):
            raise ValueError("unresolved reference member length")
        x=delta/length[:,None]
        axes=np.eye(3)[[1,2,0]]
        y=axes[None,:,:]-x[:,None,:]*x[:,[1,2,0],None]
        yn=np.linalg.norm(y,axis=2);valid=yn>=1e-8
        y=np.divide(y,yn[:,:,None],out=np.zeros_like(y),where=valid[:,:,None])
        z=np.cross(x[:,None,:],y)
        score=np.where(valid,abs(z[:,:,0]),np.inf)
        k=np.argmin(score,axis=1);ii=np.arange(n)
        basis=np.stack((x,y[ii,k],z[ii,k]),axis=2)
        ordered=np.sort(score,axis=1)
        near=ordered[:,1]-ordered[:,0]<=1e-12
        # Match scalar ordering exactly at coordinate-frame ties.
        for i in np.flatnonzero(near):basis[i]=frame(delta[i])[0]
        if not np.isfinite(basis).all():raise ValueError("unresolved reference frame")
        angles=Rotation.from_matrix(basis).as_euler("XYZ")
        if not np.isfinite(angles).all() or np.any(abs(angles[:,1])>1.3):
            raise ValueError("near parameterization singularity")
        A,Iy,Iz,J,E,G=np.array([[p[key] for key in ("A","Iy","Iz","J","E","G")]
                                 for p in data.properties]).T
        S=.9*G*A
        if self.shear_formulation=="timoshenko_consistent":
            sy=1/(1/S+ell*ell/(12*E*Iz));sz=1/(1/S+ell*ell/(12*E*Iy))
        else:sy=sz=S
        K=np.column_stack((E*A,sy,sz,G*J,E*Iy,E*Iz))
        K*=np.array([ls,ls,ls,1.,1.,1.])**2/(energy_ref*ell[:,None])
        if not np.isfinite(K).all() or np.any((K<1e-12)|(K>1e12)):
            raise ValueError("normalized section stiffness outside supported range")
        single=bool(np.all(counts==1))
        if single:
            self.d=delta/ls;self.R=basis;self.K=K
        else:
            self.d=np.repeat(delta/(ls*counts[:,None]),counts,axis=0)
            self.R=np.repeat(basis,counts,axis=0);self.K=np.repeat(K,counts,axis=0)
        start=data.positions[e[:,0]]
        station_offsets=np.r_[0,np.cumsum(counts+1,dtype=np.int64)]
        nstation=int(station_offsets[-1]);station=np.arange(nstation,dtype=int)
        self.start=station_offsets[:-1].copy();self.end=station_offsets[1:]-1
        if single:
            self.refp=np.stack((start,start+delta),axis=1).reshape(-1,3)/ls
            self.pairs=station.reshape(n,2);self.chains=list(self.pairs)
            self.owner=e.ravel().copy()
        else:
            edge=np.repeat(np.arange(n),counts+1)
            ordinal=station-station_offsets[edge]
            t=ordinal*(1./counts[edge]);t[self.end]=1.
            self.refp=(start[edge]+t[:,None]*delta[edge])/ls
            is_start=np.zeros(nstation,bool);is_start[self.start]=True
            is_end=np.zeros(nstation,bool);is_end[self.end]=True
            first=station[~is_end];self.pairs=np.column_stack((first,first+1))
            self.chains=list(np.split(station,station_offsets[1:-1]))
            self.owner=np.empty(nstation,dtype=int)
            self.owner[self.start]=e[:,0];self.owner[self.end]=e[:,1]
            self.owner[~(is_start|is_end)]=np.arange(original_groups,groups)
        self.refR=np.repeat(basis,counts+1,axis=0)
        self.groups=groups
        representatives=np.full(groups,nstation,dtype=int)
        np.minimum.at(representatives,self.owner,station)
        if np.any(representatives==nstation):raise ValueError("unresolved reference owner inventory")
        self.representatives=representatives[self.owner]
        self.indices=(6*self.owner[self.pairs][:,:,None]+np.arange(6)).reshape(total,12)-3
        self.mask=self.indices>=0


def reference_result(data,tangent_diagnostic,*,max_coordinates=6150,shear_formulation="screw",_segment_counts=None):
    """Exact stress-free state of the same discrete elastic cell."""
    c=_ReferenceCell(data,max_coordinates=max_coordinates,shear_formulation=shear_formulation,_segment_counts=_segment_counts)
    if np.any(data.strain):raise ValueError("reference response requires zero macro strain")
    edge_geometry={};relative=0.;gap=0.
    # Pairs are contiguous in original stable-edge order; evaluate the same
    # SE(3) log in bounded chunks without one SciPy call per original edge.
    offsets=c._segment_offsets if c._variable_segments else np.arange(len(c.edge_ids)+1,dtype=np.int64)*c.sub
    if offsets[-1]!=len(c.pairs):raise ValueError("reference segment inventory unresolved")
    arcs=np.empty(len(c.pairs))
    for a in range(0,len(c.pairs),8192):
        b=min(len(c.pairs),a+8192);pairs=c.pairs[a:b]
        arcs[a:b]=np.linalg.norm(_xi(c.refp[pairs],c.refR[pairs])[:,:3],axis=1)*c.ls
    for k,(eid,chain) in enumerate(zip(c.edge_ids,c.chains)):
        positions=c.refp[chain]*c.ls
        arc=arcs[offsets[k]:offsets[k+1]].copy()
        left=c.p[c.e[k,0]];right=c.p[c.e[k,1]]+c.C@c.sh[k]
        end=max(np.linalg.norm(positions[0]-left),np.linalg.norm(positions[-1]-right))
        gap=max(gap,float(end));relative=max(relative,float(max(end,np.linalg.norm((positions[-1]-positions[0])-(right-left)))/c.L[k]))
        estimate=float(np.linalg.norm(c.represented[k]-data.exact_deltas[k]))
        arc_error=float(abs(arc.sum()-c.L[k])/c.L[k])
        if arc_error>1e-8 or not np.isfinite(arc).all() or np.any(arc<=0):raise ValueError("reference arclength unresolved")
        edge_geometry[eid]=(positions,arc,arc.copy(),estimate,arc_error)
    if relative>1e-7 or not np.isfinite(relative):raise ValueError("reference endpoint geometry unresolved")
    tangent=None
    if tangent_diagnostic:
        rest=_xi(c.refp[c.pairs],c.refR[c.pairs])
        lens=np.linalg.norm(c.d,axis=1)
        tangent=condensed_tangent(c.refp,c.refR,c.refp,rest,c.pairs,lens,c.K*lens[:,None],
                                 dict(enumerate(c.owner)),c.groups,c.energy_ref,c.volume,VOIGT)
    origin=np.array([float(v) for v in data.exact_coordinates[data.root_id]])
    # Zero is the exact stress-free reference, not an iteration or
    # a division by zero in relative work/stress diagnostics.
    return dict(node_ids=tuple(c.ids),periodic_positions_relative_m=c.p,geometry_origin_m=origin,
           reference_cell_m=c.C,deformed_cell_m=c.C,macro_strain=c.eps,macro_stress_Pa=np.zeros(6),
           strain_energy_J=0.,prescribed_work_J=0.,work_relative_error=None,
           force_residual_N=0.,moment_residual_Nm=0.,equilibrium_relative=0.,
           energy_stress_relative=None,maximum_edge_endpoint_relative_error=relative,
           equilibrium_force_relative=0.,equilibrium_moment_relative=0.,
           maximum_periodic_gap_m=gap,maximum_periodic_rotation_error=0.,
           minimum_chart_margin=None,edge_geometry=edge_geometry,tangent_result=tangent,
           edge_strain_energy={eid:(0.,0.,0.,0.) for eid in c.edge_ids},
           reference_only=True)
