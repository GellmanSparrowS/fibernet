# SPDX-License-Identifier: MIT
"""Private prepared two-layer fixed-material distributed friction operator.

The existing fixed-pair constitutive law is reused. The prepared topology and
accepted history are separate; trial evaluations never mutate either. This is
sampled chord contact within a declared motion bound, not self-contact,
continuous collision detection, history migration, or an equilibrium solver.
"""
from collections.abc import Sequence, Mapping
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import cKDTree
from fibernet.core.structure_graph import StructureGraph
from ._roundoff import _require_gradual_underflow
from .planar_fiber_contact import _id as _exact_id, _scalar as _strict_scalar, _positions
from fibernet.units import LENGTH_FACTORS
from ._contact_friction_path import advance_fixed_patch_pairs,FixedSampleHistory

def sealed(x):
    a=np.ascontiguousarray(x);return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
class _FixedSurface:
    def __setattr__(self,k,v):
        if getattr(self,'_frozen',False):raise AttributeError('fixed surface immutable')
        object.__setattr__(self,k,v)
    def __init__(self,P,edges,radii,h,motion):
        if any(not isinstance(x,np.ndarray) or np.ma.isMaskedArray(x) or x.dtype!=np.float64 for x in (P,radii)):raise ValueError('explicit unmasked binary64 points/radii')
        if not isinstance(edges,np.ndarray) or np.ma.isMaskedArray(edges) or edges.dtype.kind not in 'iu':raise ValueError('exact integer edge rows')
        P=np.array(P,dtype=float,copy=True);edges=np.array(edges,dtype=np.int64,copy=True);r=np.array(radii,dtype=float,copy=True)
        if P.ndim!=2 or P.shape[1]!=3 or edges.ndim!=2 or edges.shape[1]!=2 or r.shape!=(len(edges),) or not np.isfinite(P).all() or not np.isfinite(r).all() or np.any(r<=0) or np.any(edges<0) or np.any(edges>=len(P)) or np.any(edges[:,0]==edges[:,1]) or not 1e-8<=h<=1e-2 or not 0<motion<=.1:raise ValueError('bounded material geometry')
        ends=P[edges]
        L=np.linalg.norm(ends[:,1]-ends[:,0],axis=1)
        ratio=L/h;eps=np.finfo(float).eps
        if not np.isfinite(ratio).all() or np.any(L<=0):raise ValueError('unresolved material length')
        # A sample-spacing tie at exactly N intervals is resolved to N,
        # including bounded input-unit conversion and subtraction roundoff.
        # Reject coordinates whose precision cannot resolve this convention.
        uncertainty=16*eps*(np.linalg.norm(abs(ends[:,0])+abs(ends[:,1]),axis=1)/h+ratio)
        if np.any(uncertainty>1e-8*np.maximum(ratio,1.)):raise ValueError('unresolved sample count coordinate precision')
        nearest=np.rint(ratio)
        count_ratio=np.where((nearest>=1)&(abs(ratio-nearest)<=uncertainty),nearest,ratio)
        if np.any(count_ratio>4096) or np.any(h-r>16*eps*np.maximum(h,r)):raise ValueError('reference sample spacing or count outside supported domain')
        n=np.ceil(count_ratio).astype(np.int64)
        if np.any(n<1) or n.sum()>4_000_000 or np.max(n)>4096:raise ValueError('reference sample budget')
        k=np.repeat(np.arange(len(edges),dtype=np.int32),n);s=(np.arange(len(k))-np.repeat(np.r_[0,np.cumsum(n[:-1])],n)+.5)/n[k]
        self.P=P;self.edges=edges;self.r=r;self.length=L;self.h=h;self.motion=motion;self.k=k;self.s=s;self.w=L[k]/n[k];self.sample_r=r[k]
        self.node=edges[k];self.x=self.interp(P)
        for key in ('P','edges','r','length','k','s','w','sample_r','node','x'):setattr(self,key,sealed(getattr(self,key)))
        self._frozen=True
    def interp(self,field,ids=None):
        if ids is None:n=self.node;s=self.s
        else:n=self.node[ids];s=self.s[ids]
        return field[n[:,0]]+(field[n[:,1]]-field[n[:,0]])*s[:,None]
    def add(self,D,ids,F):
        n=self.node[ids];s=self.s[ids,None];np.add.at(D,n[:,0],F*(1-s));np.add.at(D,n[:,1],F*s)
class _FixedPairs:
    def __setattr__(self,k,v):
        if getattr(self,'_frozen',False):raise AttributeError('fixed pair inventory immutable')
        object.__setattr__(self,k,v)
    def __init__(self,A,B,kn,kt,max_pairs,interface=None):
        self.A=A;self.B=B;self.kn=kn;self.kt=kt;self.interface=interface
        # Reference sample positions must be represented to finer than the
        # smallest radii/motion; conservative floating slack on all screening.
        scale=max(float(np.max(abs(A.x))),float(np.max(abs(B.x))),float(A.sample_r.max()+B.sample_r.max()+A.motion+B.motion))
        slack=64*np.finfo(float).eps*scale
        if slack>1e-4*min(A.sample_r.min(),B.sample_r.min()):raise ValueError('unresolved contact coordinate precision')
        reach=A.sample_r+B.sample_r.max()+A.motion+B.motion+slack
        tree=cKDTree(B.x);parts=[];total=0;visits=0
        for start in range(0,len(A.x),2048):
            pending=[(start,min(start+2048,len(A.x)))]
            while pending:
                lo,hi=pending.pop();counts=tree.query_ball_point(A.x[lo:hi],np.nextafter(reach[lo:hi],np.inf),return_length=True);count=int(counts.sum())
                if count>500_000:
                    if hi-lo<=1:raise ValueError('single sample broadphase budget')
                    mid=(lo+hi)//2;pending.extend([(mid,hi),(lo,mid)]);continue
                visits+=count
                if visits>3*max_pairs:raise ValueError('sample broadphase visit budget')
                if not count:continue
                aa=np.repeat(np.arange(lo,hi,dtype=np.int32),counts);bb=np.concatenate(tree.query_ball_point(A.x[lo:hi],np.nextafter(reach[lo:hi],np.inf),return_sorted=True)).astype(np.int32)
                take=np.linalg.norm(A.x[aa]-B.x[bb],axis=1)<=A.sample_r[aa]+B.sample_r[bb]+A.motion+B.motion+slack
                rows=np.column_stack((aa[take],bb[take]));total+=len(rows)
                if total>max_pairs:raise ValueError('fixed sample pair budget')
                if len(rows):parts.append(rows)
        self.pairs=np.concatenate(parts) if parts else np.empty((0,2),np.int32);self.visits=visits
        if len(self.pairs)>1:
            # KD query order above, no ID remapping or float IDs.
            a,b=self.pairs.T
            if np.any((a[1:]<a[:-1])|((a[1:]==a[:-1])&(b[1:]<=b[:-1]))):raise ValueError('unsorted pair inventory')
        self.pairs=sealed(self.pairs);self._frozen=True
    def parameters(self,ia,ib,mu):
        if self.interface is None:
            return np.full(len(ia),self.kn),np.full(len(ia),self.kt),np.full(len(ia),mu)
        groups_a,groups_b,table=self.interface
        # Map fixed material samples via their stable edge rows. Only live
        # candidates need three coefficient arrays; no per-pair storage.
        vals=table[groups_a[self.A.k[ia]],groups_b[self.B.k[ib]]]
        return vals[:,0],vals[:,1],vals[:,2]
    def evaluate(self,u,v,old_u,old_v,da,db,history,mu):
        A,B=self.A,self.B
        if not isinstance(history,FixedSampleHistory) or history.capacity!=len(self.pairs):raise ValueError('history capacity mismatch')
        for s,U,O,D in [(A,u,old_u,da),(B,v,old_v,db)]:
            if any(not isinstance(x,np.ndarray) or np.ma.isMaskedArray(x) or x.dtype!=np.float64 or x.shape!=s.P.shape or not np.isfinite(x).all() for x in (U,O,D)) or max(np.linalg.norm(U,axis=1).max(),np.linalg.norm(O,axis=1).max())>s.motion or np.linalg.norm(D,axis=1).max()>.2:raise ValueError('material motion envelope')
            for displacement in (U,O):
                current=(s.P[s.edges[:,1]]-s.P[s.edges[:,0]])+(displacement[s.edges[:,1]]-displacement[s.edges[:,0]])
                ratio=np.linalg.norm(current,axis=1)/s.length
                if not np.isfinite(ratio).all() or np.any((ratio<.5)|(ratio>2.)):raise ValueError('current/reference edge length outside [0.5,2]')
        ua=A.interp(u);vb=B.interp(v);ou=A.interp(old_u);ov=B.interp(old_v)
        capacity=len(self.pairs);size=capacity
        if size==0 and len(history.ids):raise ValueError('contact inventory omitted history')
        Fa=np.zeros_like(A.P);Fb=np.zeros_like(B.P);Ma=np.zeros_like(Fa);Mb=np.zeros_like(Fb);ids=[];spr=[];D=En=Es=0.;active=0
        for lo in range(0,size,65536):
            hi=min(lo+65536,size)
            rows=np.arange(lo,hi,dtype=np.int64);lower=lo;upper=hi
            ia,ib=self.pairs[rows].T;R=A.sample_r[ia]+B.sample_r[ib]
            # Only old or current support needs the path kernel. A history
            # outside this union fails in the shared immutable gather.
            reference=B.x[ib]-A.x[ia];now=np.linalg.norm(ua[ia]-(reference+vb[ib]),axis=1)<R;old=np.linalg.norm(ou[ia]-(reference+ov[ib]),axis=1)<R
            live=now|old;k=np.flatnonzero(live);row=rows[k];old_s=history.gather(row,start=lower,stop=upper)
            if not len(k):continue
            ia=ia[k];ib=ib[k];R=R[k];w=A.w[ia]*B.w[ib]
            # Center each pair relative to its own fixed reference sample A
            # before passing the kernel. Keep common physical moment arm.
            reference=reference[k];ac=ua[ia];bc=reference+vb[ib];oc=ou[ia];od=reference+ov[ib]
            z=advance_fixed_patch_pairs(ac,bc,oc,od,A.interp(da,ia),B.interp(db,ib),old_s,R,w,*self.parameters(ia,ib,mu),compute_loss=True)
            A.add(Fa,ia,z.force_a_N);B.add(Fb,ib,-z.force_a_N);A.add(Ma,ia,z.moment_a_Nm);B.add(Mb,ib,z.moment_b_Nm)
            D+=z.dissipation_J.sum();En+=z.normal_energy_J.sum();Es+=z.spring_energy_J.sum();active+=int(np.count_nonzero(now))
            nz=np.any(z.spring_m!=0,axis=1)
            if np.any(nz):ids.append(row[nz]);spr.append(z.spring_m[nz])
        hist=FixedSampleHistory(len(self.pairs),np.concatenate(ids) if ids else np.empty(0,np.int64),np.concatenate(spr) if spr else np.empty((0,3)))
        fs=np.linalg.norm(Fa.sum(0)+Fb.sum(0))/max(np.linalg.norm(Fa,axis=1).sum()+np.linalg.norm(Fb,axis=1).sum(),1e-30)
        origin=A.P[0];xa=(A.P-origin)+u;xb=(B.P-origin)+v
        ms=np.linalg.norm(np.cross(xa,Fa).sum(0)+np.cross(xb,Fb).sum(0)+Ma.sum(0)+Mb.sum(0));scale=max(np.max(abs(xa)),np.max(abs(xb)),1e-5)*(np.linalg.norm(Fa,axis=1).sum()+np.linalg.norm(Fb,axis=1).sum())
        if fs>1e-8 or ms>1e-8*max(scale,1e-30) or not np.isfinite([D,En,Es]).all():raise ValueError('global wrench/energy unresolved')
        return hist,dict(D_J=float(D),normal_J=float(En),spring_J=float(Es),active=active,history=len(hist.ids),force_balance=float(fs),moment_balance=float(ms/max(scale,1e-30))),(Fa,Fb,Ma,Mb)

def _id_tuple(values,name,*,sort=True):
    if (isinstance(values,(str,bytes)) or np.ma.isMaskedArray(values) or
            not isinstance(values,(Sequence,np.ndarray)) or isinstance(values,np.ndarray) and values.ndim!=1):
        raise ValueError(f'{name} needs an ordered sequence of exact IDs')
    result=tuple(_exact_id(v) for v in values)
    if not result or len(set(result))!=len(result):raise ValueError(f'{name} needs unique IDs')
    return tuple(sorted(result)) if sort else result

def _scalar(x,name,lo,hi):
    z=_strict_scalar(x,name,lo,hi)
    if isinstance(x,np.floating) and x.dtype.itemsize>8 and type(x)(z)!=x:raise ValueError(f'{name} cannot be represented exactly in float64')
    return z

@dataclass(frozen=True)
class InterlayerFrictionState:
    """Immutable accepted pose and friction history; use a returned state."""
    _owner: object = field(repr=False)
    _pose_bytes: bytes = field(repr=False)
    _history: FixedSampleHistory = field(repr=False)

    @property
    def displacement_m(self):
        return np.frombuffer(self._pose_bytes,dtype=np.float64).reshape(-1,3)

@dataclass(frozen=True)
class InterlayerFrictionResult:
    """Trial contact wrench, energies and step dissipation in SI."""
    state: InterlayerFrictionState
    node_ids: tuple[int,...]
    forces_N: np.ndarray
    moments_Nm: np.ndarray
    normal_energy_J: float
    spring_energy_J: float
    dissipation_J: float
    active_samples: int
    force_balance_relative: float
    moment_balance_relative: float

class _PreparedDistributedMaterialContact:
    def __setattr__(self,k,v):
        if getattr(self,'_frozen',False):raise AttributeError('prepared contact is immutable')
        object.__setattr__(self,k,v)
    def __init__(self,ids_a,ids_b,first,second,inventory,mu):
        self._a=ids_a;self._b=ids_b;self._first=first;self._second=second;self._inventory=inventory;self._mu=mu
        self._ids=tuple(sorted(ids_a+ids_b))
        rows={int(k):i for i,k in enumerate(self._ids)}
        self._ar=sealed(np.asarray([rows[k] for k in ids_a],dtype=np.int64))
        self._br=sealed(np.asarray([rows[k] for k in ids_b],dtype=np.int64))
        self._owner=object();self._frozen=True
    @property
    def node_ids(self):return self._ids
    @property
    def candidate_count(self):return len(self._inventory.pairs)
    def initial_state(self):
        z=np.zeros((len(self._ids),3));h=FixedSampleHistory(self.candidate_count,np.empty(0,np.int64),np.empty((0,3)))
        state=InterlayerFrictionState(self._owner,z.tobytes(),h)
        trial=self.trial(state,node_ids=self._ids,displacement_m=z,spin_increment_rad=z)
        if trial.active_samples or trial.normal_energy_J!=0.:raise ValueError('initial sampled overlap; explicit prestressed state is unsupported')
        return state
    def trial(self,state,*,node_ids,displacement_m,spin_increment_rad):
        if type(state) is not InterlayerFrictionState or state._owner is not self._owner:raise ValueError('contact state belongs to another prepared inventory')
        if type(state._pose_bytes) is not bytes or len(state._pose_bytes)!=24*len(self._ids):raise ValueError('invalid accepted contact pose')
        _require_gradual_underflow()
        if _id_tuple(node_ids,'node IDs',sort=False)!=self._ids:raise ValueError('exact prepared stable node ordering required')
        def snapshot(v):
            if not isinstance(v,np.ndarray) or np.ma.isMaskedArray(v):raise ValueError('binary64 stable-ID pose rows required')
            raw=np.asarray(v)
            if raw.dtype!=np.float64 or raw.shape!=(len(self._ids),3):raise ValueError('binary64 stable-ID pose rows required')
            data=raw.tobytes(order='C')
            values=np.frombuffer(data,dtype=np.float64).reshape(len(self._ids),3)
            if not np.isfinite(values).all():raise ValueError('finite pose required')
            return data,values
        pose_bytes,pose=snapshot(displacement_m);_,spin=snapshot(spin_increment_rad)
        a=self._ar;b=self._br;old=state.displacement_m
        hist,ledger,wrench=self._inventory.evaluate(pose[a],pose[b],old[a],old[b],spin[a],spin[b],state._history,self._mu)
        Fa,Fb,Ma,Mb=wrench;F=np.empty_like(pose);M=np.empty_like(F);F[a]=Fa;F[b]=Fb;M[a]=Ma;M[b]=Mb
        # Accepted pose and history must describe the same immutable snapshot.
        return InterlayerFrictionResult(InterlayerFrictionState(self._owner,pose_bytes,hist),self._ids,sealed(F),sealed(M),ledger['normal_J'],ledger['spring_J'],ledger['D_J'],ledger['active'],ledger['force_balance'],ledger['moment_balance'])

def _interface_table(aa,bb,groups,laws):
    if groups is None and laws is None:return None
    if not isinstance(groups,Mapping) or not isinstance(laws,Mapping):raise ValueError('explicit contact groups and interface laws required together')
    def identity(v):
        return _exact_id(v)
    checked={identity(k):identity(v) for k,v in groups.items()}
    if set(checked)!=set(aa+bb):raise ValueError('contact groups must cover exactly the opposing edges')
    ga=tuple(sorted({checked[k] for k in aa}));gb=tuple(sorted({checked[k] for k in bb}))
    if len(ga)>64 or len(gb)>64:raise ValueError('bounded interface group table')
    rows={k:i for i,k in enumerate(ga)};cols={k:i for i,k in enumerate(gb)}
    expected={(a,b) for a in ga for b in gb};values={}
    for pair,v in laws.items():
        if type(pair) is not tuple or len(pair)!=2:raise ValueError('interface key is a pair of exact group IDs')
        key=tuple(identity(x) for x in pair)
        if not isinstance(v,(Sequence,np.ndarray)) or isinstance(v,(str,bytes)) or (isinstance(v,np.ndarray) and (np.ma.isMaskedArray(v) or v.ndim!=1)) or len(v)!=3:raise ValueError('interface value is (normal density, tangent density, friction)')
        kn=_scalar(v[0],'normal density',1e-9,1e24);kt=_scalar(v[1],'tangent density',1e-9,1e24);mu=_scalar(v[2],'friction',0.,2.)
        if 0<mu<1e-12:raise ValueError('unresolved friction coefficient')
        values[key]=(kn,kt,mu)
    if set(values)!=expected:raise ValueError('interface law table must cover every opposing group pair exactly')
    for (a,b),v in values.items():
        if (b,a) in values and values[b,a]!=v:raise ValueError('reciprocal material interface properties must agree')
    arr=np.asarray([[values[a,b] for b in gb] for a in ga],dtype=np.float64)
    return sealed(np.asarray([rows[checked[k]] for k in aa],dtype=np.uint8)),sealed(np.asarray([cols[checked[k]] for k in bb],dtype=np.uint8)),sealed(arr)

def prepare_interlayer_friction(graph,*,group_a_edge_ids,group_b_edge_ids,length_unit,sample_spacing_m,motion_limit_m,normal_density_N_per_m3,tangent_density_N_per_m3,friction_coefficient,max_pairs=6_000_000,contact_groups_by_edge_id=None,interface_laws_by_group_pair=None):
    """Prepare opposing disjoint straight edge sets; stable exact IDs, SI output.

    The model is sampled normal penalty and rate-independent Coulomb friction,
    not adhesion, collision sweep, continuous curve contact or equilibrium.
    Explicit reference sample spacing is 10 nm to 1 cm and must
    not exceed any radius (within bounded binary64 roundoff). Near-integer
    reference-length/spacing ties use the integer count; unresolved coordinate
    precision is refused. Motion bound is at most 10 cm. Resolve
    grazing interaction by spatial and time refinement; bounded samples can
    miss a contact. Current/reference segment length is limited to [0.5,2].

    The current and previous displacements share reference coordinates.
    Spin increments are spatial radians. The trial state is immutable and
    can be adopted by the caller only after equilibrium is accepted.
    Material contact densities are explicit, not inferred from beam E.
    Optional contact group IDs and complete reciprocal interface tables
    supersede the homogeneous scalar values. Each table entry explicitly
    gives normal density, tangential density and friction coefficient.
    """
    _require_gradual_underflow()
    if not isinstance(graph,StructureGraph) or graph.dimension!=3 or not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:raise ValueError('explicit 3D graph and length unit required')
    if not 2<=len(graph.edges)<=1_000_000 or not 4<=len(graph.nodes)<=2_000_000:raise ValueError('bounded two-layer graph required')
    edge_inventory={_exact_id(k) for k in graph.edges};node_inventory={_exact_id(k) for k in graph.nodes}
    if type(max_pairs) is not int or not 1<=max_pairs<=6_000_000:raise ValueError('bounded material candidate budget')
    h=_scalar(sample_spacing_m,'sample spacing',1e-8,1e-2);motion=_scalar(motion_limit_m,'motion limit',1e-12,.1)
    kn=_scalar(normal_density_N_per_m3,'normal density',1e-9,1e24);kt=_scalar(tangent_density_N_per_m3,'tangent density',1e-9,1e24);mu=_scalar(friction_coefficient,'friction',0.,2.)
    if 0<mu<1e-12:raise ValueError('unresolved friction coefficient')
    aa=_id_tuple(group_a_edge_ids,'group A edge IDs');bb=_id_tuple(group_b_edge_ids,'group B edge IDs')
    if set(aa)&set(bb) or set(aa+bb)!=edge_inventory:raise ValueError('two disjoint edge groups must cover every graph edge')
    interface=_interface_table(aa,bb,contact_groups_by_edge_id,interface_laws_by_group_pair)
    fac=float(LENGTH_FACTORS[length_unit])
    def surface(eids):
        ids=set();ends=[];r=[]
        for k in eids:
            if k not in graph.edges:raise ValueError('unknown edge ID')
            e=graph.edges[k]
            if _exact_id(e.edge_id)!=k or e.internal_points is not None and np.size(e.internal_points):raise ValueError('explicit straight stable edges required')
            a,b=_exact_id(e.node_i),_exact_id(e.node_j)
            if a==b or a not in graph.nodes or b not in graph.nodes:raise ValueError('invalid material edge endpoints')
            a,b=int(a),int(b);ids.update((a,b));ends.append((a,b));r.append(_scalar(e.radius,'radius',1e-9/fac,.025/fac)*fac)
        ids=tuple(sorted(ids));mapping={k:i for i,k in enumerate(ids)}
        points=[]
        for k in ids:
            node=graph.nodes[k]
            if _exact_id(node.node_id)!=k:raise ValueError('node identity mismatch')
            v=node.position
            if type(v) is not np.ndarray or v.dtype!=np.float64:
                if np.ma.isMaskedArray(v) or not isinstance(v,(tuple,list,np.ndarray)) or np.shape(v)!=(3,):raise ValueError('ordered unmasked 3D coordinates required')
                v=tuple(_scalar(x,'graph position',-1/fac,1/fac) for x in v)
            points.append(v)
        P=_positions(points,'graph position',fac);E=np.asarray([(mapping[a],mapping[b]) for a,b in ends],dtype=np.int64)
        return ids,_FixedSurface(P,E,np.asarray(r,dtype=float),h,motion)
    ids_a,A=surface(aa);ids_b,B=surface(bb)
    if set(ids_a)&set(ids_b) or set(ids_a+ids_b)!=node_inventory:raise ValueError('opposing layers must have disjoint, complete node inventories')
    return _PreparedDistributedMaterialContact(ids_a,ids_b,A,B,_FixedPairs(A,B,kn,kt,max_pairs,interface),mu)
