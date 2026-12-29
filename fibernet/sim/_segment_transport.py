# SPDX-License-Identifier: MIT
"""Packed edge-wise series conductance from packed positive arc lengths.

No mechanics or graph construction. The caller owns matching stable edge IDs,
segment offsets, the reference conductance and physical area convention.
Frexp exponent scaling avoids intermediate overflow in L²/L0.
"""
import numpy as np

def _real_vector(value,name):
    if np.ma.isMaskedArray(value):raise ValueError(name+' may not be masked')
    a=np.asarray(value)
    if a.ndim!=1 or a.dtype.kind not in 'fiu' or not len(a):
        raise ValueError(name+' must be a real nonempty one-dimensional array')
    b=a.astype(np.float64,copy=False)
    with np.errstate(over='ignore',invalid='ignore'):
        if not np.array_equal(b.astype(a.dtype),a):
            raise ValueError(name+' must be exactly representable as binary64')
    if not np.all(np.isfinite(b)&(b>0.)):
        raise ValueError(name+' must be finite and positive')
    return b

def _sum_scaled(m,e,offset,counts):
    emax=np.maximum.reduceat(e,offset[:-1])
    with np.errstate(under='ignore'):
        s=np.add.reduceat(np.ldexp(m,e-np.repeat(emax,counts)),offset[:-1])
    sm,se=np.frexp(s)
    return sm,se.astype(np.int64)+emax

def _series_conductance(reference_S,offsets,reference_arc_m,deformed_arc_m,*,area_policy):
    """Return a detached binary64 vector, in caller-supplied edge order.

    reference_S is the whole-edge conductance at reference geometry.
    fixed_area: R/R0=sum(L)/sum(L0).
    volume_preserving: R/R0=sum(L²/L0)/sum(L0), conserving each segment volume.
    No interpretation of material/radius, no stale-geometry certification.
    """
    if type(area_policy) is not str or area_policy not in ('fixed_area','volume_preserving'):
        raise ValueError('unknown area policy')
    g=_real_vector(reference_S,'reference conductance')
    a=_real_vector(reference_arc_m,'reference arc')
    b=_real_vector(deformed_arc_m,'deformed arc')
    if np.ma.isMaskedArray(offsets):raise ValueError('masked offsets')
    off=np.asarray(offsets)
    if off.ndim!=1 or off.dtype.kind not in 'iu' or len(off)!=len(g)+1:
        raise ValueError('offsets must be aligned integer boundaries')
    if np.any(off<0) or np.any(off>len(a)) or len(a)!=len(b):
        raise ValueError('segment bounds mismatch')
    off=off.astype(np.int64,copy=False)
    counts=np.diff(off)
    if off[0]!=0 or off[-1]!=len(a) or np.any(counts<=0):
        raise ValueError('nonempty partition required')
    am,ae=np.frexp(a);bm,be=np.frexp(b)
    ae=ae.astype(np.int64);be=be.astype(np.int64)
    nm,ne=_sum_scaled(am,ae,off,counts)
    if area_policy=='fixed_area':dm,de=_sum_scaled(bm,be,off,counts)
    else:dm,de=_sum_scaled(bm*bm/am,2*be-ae,off,counts)
    gm,ge=np.frexp(g)
    with np.errstate(over='ignore',under='ignore'):
        out=np.ldexp(gm*nm/dm,ge.astype(np.int64)+ne-de)
    if not np.all(np.isfinite(out)&(out>=np.finfo(float).tiny)):
        raise ValueError('result conductance outside normal binary64 range')
    return out

def conductance_from_segment_arclengths(edge_ids,segment_offsets,reference_arc_m,deformed_arc_m,reference_conductance_S_by_id,*,area_policy):
    """Stable-ID mapping for the existing DC solve, no duplicate graph.

    The arrays and ordered edge IDs are a caller-owned geometry snapshot.
    Every reference conductance is explicit and must match one edge ID.
    Returns a standard detached dict, not an equilibrium/provenance claim.
    """
    if np.ma.isMaskedArray(edge_ids) or not isinstance(edge_ids,np.ndarray):
        raise ValueError('edge_ids must be an explicit unmasked integer array')
    if edge_ids.ndim!=1 or edge_ids.dtype.kind not in 'iu' or not len(edge_ids):
        raise ValueError('edge_ids must be a nonempty exact integer vector')
    limit=np.iinfo(np.int64).max
    if np.any(edge_ids<0) or np.any(edge_ids>limit) or np.unique(edge_ids).size!=len(edge_ids):
        raise ValueError('edge_ids must be unique nonnegative int64 identities')
    if type(reference_conductance_S_by_id) is not dict or len(reference_conductance_S_by_id)!=len(edge_ids):
        raise ValueError('reference conductance must map all and only current stable edge IDs')
    for k in reference_conductance_S_by_id:
        if isinstance(k,(bool,np.bool_)) or not isinstance(k,(int,np.integer)) or not 0<=int(k)<=limit:
            raise ValueError('reference key must be an exact nonnegative int64 ID')
    def value(k):
        v=reference_conductance_S_by_id[k]
        if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer,float,np.floating)):
            raise ValueError('reference conductance must be an explicit real scalar')
        try:fv=float(v)
        except (OverflowError,ValueError) as exc:raise ValueError('reference conductance outside binary64') from exc
        if not np.isfinite(fv) or fv<=0 or (int(v)!=int(fv) if isinstance(v,(int,np.integer)) else v!=fv):
            raise ValueError('reference conductance must be positive binary64 without rounding input')
        return fv
    try:ref=np.fromiter((value(k) for k in map(int,edge_ids)),dtype=np.float64,count=len(edge_ids))
    except KeyError as exc:raise ValueError('reference conductance must map all and only current stable edge IDs') from exc
    out=_series_conductance(ref,segment_offsets,reference_arc_m,deformed_arc_m,area_policy=area_policy)
    return dict(zip(map(int,edge_ids),map(float,out)))
