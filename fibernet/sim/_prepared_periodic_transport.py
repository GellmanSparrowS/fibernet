"""Caller-owned fixed candidate topology, active support can open/reclose.

Reuses an owned exact-ID snapshot and a single exact positive-support plan.
All positive components and winding ranks are kept; zero edges remain in
the public row inventory. No mutable graph is cached or globally retained.
"""
from collections import deque
from collections.abc import Mapping
from numbers import Integral
import numpy as np
from scipy.sparse import coo_matrix
from scipy.linalg import lstsq
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._transport_graph import transport_graph_snapshot
from fibernet.sim.linear_transport import (PeriodicLinearTransport,_periodic_sparse_component,
    _periodic_winding_rank,_periodic_transport_result,_PERIODIC_DENSE_NODES,_PERIODIC_DENSE_EDGES,
    _PERIODIC_SPARSE_MAX_CONTRAST,_PERIODIC_MAX_NODES,_PERIODIC_MAX_EDGES)

_PACKED_MAX_NODES=1000000
_PACKED_MAX_EDGES=8000000
_PACKED_GENERIC_MAX_NODES=288000
_PACKED_GENERIC_MAX_EDGES=2500000

def _packed_integer(value,shape,label,*,nonnegative=True):
    if type(value) is not np.ndarray or value.dtype.kind not in "iu" or value.shape!=shape:
        raise ValueError(f"{label} must be a plain integral array of exact shape")
    if value.size and value.dtype.kind=="u" and int(value.max())>np.iinfo(np.int64).max:
        raise ValueError(f"{label} outside int64")
    v=np.array(value,dtype=np.int64,copy=True)
    if nonnegative and np.any(v<0):raise ValueError(f"{label} must be nonnegative")
    return v

class _PreparedActive:
    @classmethod
    def from_arrays(cls,node_ids,edge_ids,endpoints,image_shifts,positions,length_factor):
        if type(node_ids) is not np.ndarray or node_ids.ndim!=1 or type(edge_ids) is not np.ndarray or edge_ids.ndim!=1:
            raise ValueError("plain ordered ID arrays required")
        N,M=len(node_ids),len(edge_ids)
        if not 1<=N<=_PACKED_MAX_NODES or M>_PACKED_MAX_EDGES:
            raise ValueError("packed periodic transport exceeds bounded topology")
        ids=_packed_integer(node_ids,(N,),"node_ids")
        keys=_packed_integer(edge_ids,(M,),"edge_ids")
        if len(np.unique(ids))!=N or len(np.unique(keys))!=M:
            raise ValueError("duplicate stable IDs")
        end=_packed_integer(endpoints,(M,2),"endpoints")
        if np.any(end[:,0]==end[:,1]):raise ValueError("each edge needs two distinct existing endpoint IDs")
        shifts=_packed_integer(image_shifts,(M,3),"image_shifts",nonnegative=False)
        if np.any(shifts<-(2**31-1)) or np.any(shifts>2**31-1):
            raise ValueError("bounded integer shift triples required")
        # Exact public IDs remain int64. Internal row indices and bounded
        # individual image shifts fit signed int32; all accumulated lifts
        # continue to use int64.
        shifts=shifts.astype(np.int32)
        order=np.argsort(ids,kind="stable");nodes=ids[order]
        ij=np.searchsorted(nodes,end)
        if np.any(ij>=N) or not np.array_equal(nodes[ij],end):
            raise ValueError("unknown stable endpoint ID")
        ij=ij.astype(np.int32);del end,ids
        owned_positions=None
        if positions is not None:
            if type(positions) is not np.ndarray or positions.dtype.kind not in "iuf" or positions.shape!=(N,3):
                raise ValueError("positions must be a plain real (N,3) array")
            with np.errstate(over="ignore",under="ignore",invalid="ignore"):
                pos=np.array(positions,dtype=np.float64,copy=True)
            if not np.isfinite(pos).all() or np.any((positions!=0)&(pos==0)):
                raise ValueError("unrepresentable positions")
            owned_positions=pos[order];owned_positions.flags.writeable=False
        obj=cls.__new__(cls)
        obj.ids=nodes;obj.edge_ids=tuple(map(int,keys))
        obj._keys=keys;obj._nodes=nodes;obj._ij=ij;obj._shifts=shifts
        obj._positions=owned_positions;obj._length_factor=length_factor
        for x in (obj._keys,obj._nodes,obj._ij,obj._shifts):x.flags.writeable=False
        obj._plan=None;obj._mask=None;obj.plan_builds=0;obj._packed=True
        return obj
    def __init__(self,graph,image_shift,length_factor):
        if not isinstance(graph,StructureGraph) or graph.dimension!=3 or not 1<=len(graph.nodes)<=_PERIODIC_MAX_NODES or len(graph.edges)>_PERIODIC_MAX_EDGES:
            raise ValueError("bounded 3D graph only")
        ids,eids,positions,ends=transport_graph_snapshot(graph)
        self._positions=positions;self._length_factor=length_factor;self._positions.flags.writeable=False
        self.ids=tuple(ids);self.edge_ids=tuple(eids)
        self._keys=np.asarray(eids,dtype=np.int64);self._nodes=np.asarray(ids,dtype=np.int64)
        self._ij=np.searchsorted(self._nodes,np.asarray(ends,dtype=np.int64).reshape(-1,2))
        self._shifts=np.zeros((len(eids),3),np.int64)
        if not isinstance(image_shift,Mapping):raise ValueError("shift mapping required")
        rows={e:i for i,e in enumerate(eids)}
        for k,v in image_shift.items():
            if not isinstance(k,Integral) or isinstance(k,(bool,np.bool_)) or k not in rows:
                raise ValueError("known integer shift IDs required")
            if np.ma.isMaskedArray(v) or not isinstance(v,(list,tuple,np.ndarray)) or np.ndim(v)!=1 or len(v)!=3 or any(not isinstance(x,Integral) or isinstance(x,(bool,np.bool_)) or abs(int(x))>2**31-1 for x in v):
                raise ValueError("bounded integer shift triples required")
            self._shifts[rows[k]]=v
        for x in (self._keys,self._nodes,self._ij,self._shifts):x.flags.writeable=False
        self._plan=None;self._mask=None;self.plan_builds=0;self._packed=False
    def _prepare(self,mask,cell,*,allow_grid=True):
        active=np.flatnonzero(mask)
        N=len(self.ids);M=len(self.edge_ids)
        ij=self._ij if len(active)==M else self._ij[active]
        if not len(active):return (),0,False
        # Reuse exact verified constructive grid topology for full positive
        # support. The plan uses integer winding rows, independent of later
        # changes in the supplied physical cell or conductance values.
        if allow_grid and self._positions is not None and len(active)==M and N>=4096 and round(N**(1/3))**3==N and 3*N<=M<=9*N:
            from ._periodic_grid_tree import _regular_grid_tree_plan
            candidate=_regular_grid_tree_plan(self._positions,cell/self._length_factor,ij,self._shifts,mask)
            if candidate is not None:
                D,tree,_=candidate
                wind=np.unique(D[np.any(D!=0,axis=1)],axis=0)
                rank=_periodic_winding_rank([tuple(map(int,v)) for v in wind])
                if rank==3:
                    if self._packed and M>=2000000:
                        from ._periodic_packed_incidence import _PackedIncidence
                        B=_PackedIncidence(ij,N,candidate[2])
                    else:
                        B=coo_matrix((np.tile([-1.,1.],M),(np.repeat(np.arange(M),2),ij.ravel())),shape=(M,N)).tocsr()
                    return ((active,B,D.astype(float),tree,rank),),rank,True
        if self._packed and (N>_PACKED_GENERIC_MAX_NODES or M>_PACKED_GENERIC_MAX_EDGES):
            from ._periodic_connected_tree import connected_tree
            shifts=self._shifts if len(active)==M else self._shifts[active]
            # Isolated listed stations have no active incidence or energy.
            # Remove them only from the solver's gauge, never from the exact
            # candidate edge inventory. Multiple nonempty components still
            # require the ordinary bounded generic owner.
            occupied=np.zeros(N,dtype=bool)
            occupied[ij[:,0]]=True;occupied[ij[:,1]]=True
            active_N=int(np.count_nonzero(occupied))
            if active_N!=N:
                local=np.full(N,-1,dtype=np.int32)
                local[occupied]=np.arange(active_N,dtype=np.int32)
                solve_ij=local[ij]
                del local
            else:solve_ij=ij
            plan=connected_tree(solve_ij,shifts,active_N)
            if plan is None:
                from ._periodic_connected_components import component_plans
                components,rank=component_plans(solve_ij,shifts,active,active_N)
                return components,rank,True
            D,tree=plan
            wind=np.unique(D[np.any(D!=0,axis=1)],axis=0)
            rank=_periodic_winding_rank([tuple(map(int,v)) for v in wind])
            if rank==0:return (),0,True
            # Reference only, optional. Missing axis edges no longer prevent
            # exact connectivity because it was independently proved above.
            grid=None
            if self._positions is not None and active_N==N:
                from ._periodic_grid_tree import _grid_plan
                grid=_grid_plan(self._positions,cell/self._length_factor,solve_ij,shifts,np.ones(len(active)))
            del shifts
            from ._periodic_packed_incidence import _PackedIncidence
            B=_PackedIncidence(solve_ij,active_N,grid)
            return ((active,B,D.astype(float),tree,rank),),rank,True
        src=ij.ravel();dst=ij[:,::-1].ravel();order=np.argsort(src,kind='stable')
        ptr=np.r_[0,np.cumsum(np.bincount(src,minlength=N))]
        adjacent=dst[order]
        large=N>8000 or M>32768
        seen=np.zeros(N,bool);lift=np.zeros((N,3),np.int64)
        local=np.full(N,-1,np.int64);components=[];winding=[]
        for root in np.flatnonzero(np.diff(ptr)):
            if seen[root]:continue
            seen[root]=True;stack=deque([root]);members=[root];tree=[];arcs=[]
            while stack:
                a=stack.popleft() if large else stack.pop()
                # Each outgoing record is a distinct positive oriented edge.
                for k in range(ptr[a],ptr[a+1]):
                    arc=order[k];eid=active[arc//2];s=1-2*(arc%2);b=adjacent[k];arcs.append(eid)
                    if not seen[b]:
                        seen[b]=True;stack.append(b);members.append(b)
                        lift[b]=lift[a]+s*self._shifts[eid];tree.append((b,a,eid,s))
            ee=np.unique(np.asarray(arcs,dtype=np.int64))
            ends=self._ij[ee]
            cyc=self._shifts[ee]+lift[ends[:,0]]-lift[ends[:,1]]
            if np.max(abs(cyc))>2**53:raise ValueError("inexact winding magnitude")
            unique=np.unique(cyc[np.any(cyc!=0,axis=1)],axis=0)
            if not len(unique):continue
            wind=[tuple(map(int,v)) for v in unique]
            rank=_periodic_winding_rank(wind);winding.extend(wind)
            rows=np.array(sorted(m for m in members if m!=root),dtype=np.int64)
            local[rows]=np.arange(len(rows),dtype=np.int64);local[root]=len(rows)
            cols=local[ends];D=cyc.astype(float)
            if len(members)<=_PERIODIC_DENSE_NODES and len(ee)<=_PERIODIC_DENSE_EDGES:
                B=np.zeros((len(ee),len(rows)))
                for k,sign in enumerate((-1.,1.)):
                    keep=cols[:,k]!=len(rows)
                    B[np.flatnonzero(keep),cols[keep,k]]=sign
                local_tree=None
            else:
                B=coo_matrix((np.tile([-1.,1.],len(ee)),
                    (np.repeat(np.arange(len(ee)),2),cols.ravel())),shape=(len(ee),len(members))).tocsr()
                local_tree=[(int(local[v]),int(local[p]),int(np.searchsorted(ee,e)),int(d)) for v,p,e,d in tree]
            components.append((ee,B,D,local_tree,rank))
            local[np.r_[rows,root]]=-1
        return tuple(components),_periodic_winding_rank(winding),False
    def solve(self,cell,cond,*,edge_ids):
        if any(type(x) is not np.ndarray for x in (cell,cond,edge_ids)):
            raise ValueError("plain ordered numeric arrays required")
        if cell.dtype.kind not in 'iuf' or cond.dtype.kind not in 'iuf' or edge_ids.dtype.kind not in 'iu' or edge_ids.shape!=self._keys.shape:
            raise ValueError("exact ordered stable IDs and real inputs required")
        # Compare like integer dtypes; NumPy versions may promote mixed
        # signed/unsigned 64-bit comparisons to float64 and round IDs.
        if ((edge_ids.dtype.kind=='u' and edge_ids.size and int(edge_ids.max())>np.iinfo(np.int64).max)
                or not np.array_equal(edge_ids.astype(np.int64,copy=False),self._keys)):
            raise ValueError("exact ordered stable IDs required")
        A=np.array(cell,dtype=np.float64,copy=True);g=np.array(cond,dtype=np.float64,copy=True)
        if A.shape!=(3,3) or not np.isfinite(A).all() or g.shape!=(len(self._keys),) or not np.isfinite(g).all() or np.any(g<0) or np.any((cond!=0)&(g==0)) or np.any((g!=0)&((g<1e-100)|(g>1e100))):
            raise ValueError("explicit complete bounded numerical conductance required")
        span=float(np.max(abs(A)))
        if not 1e-12<=span<=1e6:raise ValueError("cell outside SI range")
        An=A/span;vol=np.linalg.det(An)
        if vol<=0 or np.linalg.cond(An)>1e4:raise ValueError("unresolved cell")
        mask=g>0
        if self._mask is None or not np.array_equal(mask,self._mask):
            # Swap only a completely constructed plan; errors preserve old plan.
            plan,rank,grid=self._prepare(mask,A)
            self._plan=(plan,rank,grid);self._mask=np.array(mask,copy=True);self.plan_builds+=1
        plan,rank,grid=self._plan
        try:
            return self._evaluate_plan(plan,rank,g,An,span,vol)
        except ValueError:
            if not grid or (self._packed and (len(self.ids)>_PACKED_GENERIC_MAX_NODES or len(self.edge_ids)>_PACKED_GENERIC_MAX_EDGES)):
                raise
            # As in the one-shot owner, a specialized numerical path cannot
            # reject a state that the existing generic traversal resolves.
            # Cache the generic support plan only after its physical gates pass.
            plan,rank,_=self._prepare(mask,A,allow_grid=False)
            out=self._evaluate_plan(plan,rank,g,An,span,vol)
            self._plan=(plan,rank,False);self.plan_builds+=1
            return out

    def _evaluate_plan(self,plan,rank,g,An,span,vol):
        currents=np.zeros((len(g),3));responses=[]
        from ._periodic_small_component_batch import _SmallPeriodicBatch
        for component in plan:
            if isinstance(component,_SmallPeriodicBatch):
                responses.extend(component.evaluate(g,currents));continue
            ee,B,D,tree,r=component
            gg=g[ee];scale=float(gg.max())
            if gg.min()/scale<1e-12:raise ValueError("unresolved conducting contrast")
            if tree is None:
                sqrtg=np.sqrt(gg/scale);M=sqrtg[:,None]*B;U=sqrtg[:,None]*D
                phi,_,rk,_=lstsq(M,U,cond=1e-10,lapack_driver="gelsd")
                if rk!=B.shape[1]:raise ValueError("unresolved dense component")
                Z=U-M@phi;I=sqrtg[:,None]*Z
            else:
                if gg.min()/scale<1/_PERIODIC_SPARSE_MAX_CONTRAST:raise ValueError("unresolved sparse contrast")
                Z,I=_periodic_sparse_component(B,D,gg/scale,tree,r)
            C=Z.T@Z
            if not np.isfinite(C).all() or np.linalg.norm(D.T@I-C)>2e-9*np.linalg.norm(C) or np.linalg.norm(B.T@I)>2e-9*np.linalg.norm(I):
                raise ValueError("unresolved current/energy balance")
            currents[ee]=scale*I;responses.append(np.sqrt(scale)*Z)
        return _periodic_transport_result(self.edge_ids,rank,responses,An,span,vol,currents)


class PreparedPeriodicLinearTransport:
    """Reusable periodic electrical topology with exact active-support refresh.

    The plan retains detached node/edge IDs, endpoints and integer images.
    Geometry does not infer any branch conductance. Supply all conductances
    including zero links at each step. The last exact positive-support mask is
    cached; altered support is rebuilt before solving. No global cache,
    implicit material law or mutation of the source graph. Calls on one plan
    are serialized; independent plans can be used independently.
    """

    def __init__(self, graph, image_shift, *, length_unit):
        from fibernet.units import LENGTH_FACTORS
        from threading import RLock
        if not isinstance(length_unit, str) or length_unit not in LENGTH_FACTORS:
            raise ValueError("explicit length unit required")
        self._length_factor = LENGTH_FACTORS[length_unit]
        self._owner = _PreparedActive(graph, image_shift,self._length_factor)
        self._lock = RLock()

    @classmethod
    def from_arrays(cls,node_ids,edge_ids,endpoints,image_shifts,*,length_unit,positions=None):
        from fibernet.units import LENGTH_FACTORS
        from threading import RLock
        if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
            raise ValueError("explicit length unit required")
        obj=cls.__new__(cls)
        obj._length_factor=LENGTH_FACTORS[length_unit]
        obj._owner=_PreparedActive.from_arrays(node_ids,edge_ids,endpoints,image_shifts,positions,obj._length_factor)
        obj._lock=RLock()
        return obj

    @property
    def edge_ids(self):
        """Immutable ordered IDs of every candidate electrical branch."""
        return self._owner.edge_ids

    def solve(self, cell, conductance_S, *, edge_ids=None):
        """Return the periodic tensor and edge currents for this state.

        Cell columns use the preparation length unit. Conductances are in
        siemens. A complete stable-ID mapping is the ordinary interface.
        For a numerical ndarray, pass an equally ordered integral edge_ids
        ndarray explicitly (large-array path). No implicit row alignment.
        """
        from numbers import Real
        if np.ma.isMaskedArray(cell) or (isinstance(cell, (list,tuple)) and any(np.ma.isMaskedArray(row) for row in cell)):
            raise ValueError("unmasked 3x3 cell required")
        try:
            raw=np.asarray(cell,dtype=object)
        except (TypeError,ValueError,OverflowError) as exc:
            raise ValueError("real 3x3 cell required") from exc
        if raw.shape!=(3,3) or any(not isinstance(x,Real) or isinstance(x,(bool,np.bool_)) for x in raw.flat):
            raise ValueError("real 3x3 cell required")
        try:
            A=np.asarray(raw,dtype=np.float64)*self._length_factor
        except (TypeError,ValueError,OverflowError) as exc:
            raise ValueError("invalid SI cell") from exc
        if isinstance(conductance_S,Mapping):
            if edge_ids is not None:
                raise ValueError("edge_ids is only required for ordered arrays")
            expected=set(self.edge_ids)
            if any(not isinstance(k,Integral) or isinstance(k,(bool,np.bool_)) or k not in expected for k in conductance_S) or set(conductance_S)!=expected:
                raise ValueError("use known stable IDs with complete conductances")
            g=np.empty(len(self.edge_ids),dtype=np.float64)
            for i,eid in enumerate(self.edge_ids):
                value=conductance_S[eid]
                if not isinstance(value,Real) or isinstance(value,(bool,np.bool_)):
                    raise ValueError("real conductance required")
                try:
                    v=float(value)
                except (TypeError,ValueError,OverflowError) as exc:
                    raise ValueError("conductance outside supported range") from exc
                if v==0. and value!=0:
                    raise ValueError("nonzero conductance underflow")
                g[i]=v
            keys=self._owner._keys
        else:
            if type(conductance_S) is not np.ndarray or type(edge_ids) is not np.ndarray:
                raise ValueError("use a complete stable-ID mapping or numerical array with ordered edge_ids")
            g=conductance_S;keys=edge_ids
        with self._lock:
            return self._owner.solve(A,g,edge_ids=keys)
