# SPDX-License-Identifier: MIT
"""Private compact storage for validated large periodic circular members."""
import numpy as np

_SECTION_ORDER=("E","G","A","Iy","Iz","J")


class _PackedPeriodicMembers:
    """Contiguous numerical rows; stable external IDs remain Python integers.

    The row order is the original exact sorted-edge order. Internal node/edge
    offsets fit int32 under the separate iterative graph size limits.
    """
    def __init__(self,count,ids,rows,shifts):
        if not 1<=count<=1_000_000 or not 1<=len(ids)<=167000:
            raise ValueError("packed periodic member size")
        self.keys=np.empty(count,dtype=object)
        self.row_indices=np.empty((count,2),dtype=np.int32)
        self.deltas=np.empty((count,3),dtype=np.float64)
        self.properties=np.empty((count,6),dtype=np.float64)
        self.lengths=np.empty(count,dtype=np.float64)
        self.node_ids=tuple(ids);self.rows=rows;self.shifts=shifts
        self.count=0

    def append(self,row,length):
        i,j,d,p,key=row;k=self.count
        self.keys[k]=key
        self.row_indices[k]=self.rows[i],self.rows[j]
        self.deltas[k]=d
        self.properties[k]=[p[name] for name in _SECTION_ORDER]
        self.lengths[k]=length
        self.count+=1

    def __len__(self):return self.count

    def __getitem__(self,k):
        if isinstance(k,slice):return [self[i] for i in range(*k.indices(self.count))]
        if k<0:k+=self.count
        if not 0<=k<self.count:raise IndexError(k)
        i,j=self.row_indices[k]
        return (self.node_ids[i],self.node_ids[j],self.deltas[k],
                dict(zip(_SECTION_ORDER,map(float,self.properties[k]))),self.keys[k])

    def __iter__(self):
        for k in range(self.count):yield self[k]

    def seal(self):
        if self.count!=len(self.row_indices):raise ValueError("incomplete packed periodic members")
        # Interleaving i,+ and j,- before the stable sort reproduces the
        # original per-node append order, including parallel/self edges.
        pairs=self.row_indices;order=np.argsort(pairs.ravel(),kind="stable")
        self.ptr=np.r_[0,np.cumsum(np.bincount(pairs.ravel(),minlength=len(self.node_ids)))]
        self.edge_indices=(order//2).astype(np.int32);side=order%2
        self.neighbors=pairs[self.edge_indices,1-side]
        self.signs=(1-2*side).astype(np.int8)
        for a in (self.keys,self.row_indices,self.deltas,self.properties,self.lengths,
                  self.ptr,self.edge_indices,self.neighbors,self.signs):
            a.setflags(write=False)
        return _PackedPeriodicAdjacency(self)


class _PackedPeriodicAdjacency:
    def __init__(self,members):self.members=members

    def __getitem__(self,nid):
        m=self.members;i=m.rows[nid]
        for at in range(int(m.ptr[i]),int(m.ptr[i+1])):
            j,k,sign=int(m.neighbors[at]),int(m.edge_indices[at]),int(m.signs[at])
            shift=m.shifts.get(m.keys[k],(0,0,0))
            yield m.node_ids[j],shift if sign==1 else tuple(-x for x in shift)


class _PackedPeriodicEnds:
    """Row-index end triples for the independent dual routing calculation."""
    def __init__(self,members):self.members=members

    def __len__(self):return len(self.members)

    def __getitem__(self,k):
        if k<0 or k>=len(self):raise IndexError(k)
        a,b=self.members.row_indices[k]
        return int(a),int(b),self.members.keys[k]
