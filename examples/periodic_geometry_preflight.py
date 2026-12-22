"""Check lifted straight periodic capsules independently of the voxel grid.

Intersection means geometrical overlap, never a new mechanical/electrical
connection. Covered means a sufficient capsule-union inclusion certificate;
failure to certify is not a proof that any part is exposed.
"""
from collections.abc import Mapping
from fractions import Fraction
from itertools import product
from numbers import Integral, Real

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.units import LENGTH_FACTORS
from fibernet.utils.geometry import segment_distance

_PAD = 1e-10
_MAX_IMAGES = 150_000
_MAX_EXACT = 4_096


def _exact_ball_interval(a, b, c, d, start, stop, radius_difference):
    """Check both endpoint balls; their containing reduced capsule is convex."""
    if radius_difference < 0 or not 0 <= start <= stop <= 1:
        return False
    delta = tuple(y - x for x, y in zip(c, d))
    norm2 = sum(v*v for v in delta)
    if not norm2:
        return False
    for t in (start, stop):
        offset = tuple(x + t*(y-x) - z for x, y, z in zip(a, b, c))
        proj = min(Fraction(1), max(Fraction(0), sum(x*y for x, y in zip(offset, delta))/norm2))
        if sum((x-proj*y)**2 for x, y in zip(offset, delta)) > radius_difference**2:
            return False
    return True


def _coverage_interval(a, b, c, d, margin):
    """Conservative centerline interval whose entire radius-ball fits in a blocker."""
    if margin <= 0:
        return None
    delta, other = b-a, d-c
    other2 = other @ other

    def inside(t):
        off=a+t*delta-c
        u=np.clip((off@other)/other2,0.,1.)
        return np.linalg.norm(off-u*other) <= margin

    dist, p, _=segment_distance(a,b,c,d)
    if dist>margin:
        return None
    mid=np.clip((p-a)@delta/(delta@delta),0.,1.)
    if not inside(mid):
        return None
    bounds=[]
    for end in (0.,1.):
        if inside(end):
            bounds.append(end)
            continue
        lo,hi=mid,end
        for _ in range(44):
            center=.5*(lo+hi)
            if inside(center):
                lo=center
            else:
                hi=center
        bounds.append(lo)
    return tuple(bounds)


def periodic_preflight(graph, cell_lengths, shifts, *, length_unit, coverage_margin_m=0.):
    """Inspect at most 128 straight capsules in an orthogonal periodic cell.

    Each reported coverage certificate refers to removing that single edge;
    simultaneous removal can invalidate its blockers. Pairs are unordered,
    with the reported lattice image applied to the second edge. A shared
    lifted endpoint is intended connectivity, not a clearance certificate:
    the extended-overlap test trims both axes by 2*(r1+r2) from the joint;
    overlap on just one extended axis can still occur.
    """
    if not isinstance(graph,StructureGraph) or graph.dimension!=3 or not (
        1<=len(graph.edges)<=128 and 1<=len(graph.nodes)<=256
    ):
        raise ValueError("expected bounded 3D graph (1–128 edges, 1–256 nodes)")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit length unit required")
    if np.ma.isMaskedArray(cell_lengths):
        raise ValueError("unmasked orthogonal lengths required")
    raw_box=np.asarray(cell_lengths,dtype=object)
    if raw_box.shape!=(3,) or any(
        not isinstance(v,Real) or isinstance(v,(bool,np.bool_)) for v in raw_box
    ):
        raise ValueError("real orthogonal lengths required")
    box=np.asarray(raw_box,float)
    if box.shape!=(3,) or not np.isfinite(box).all() or min(box)<=0:
        raise ValueError("positive orthogonal lengths required")
    scale=float(max(box))
    cell=box/scale
    metres=scale*LENGTH_FACTORS[length_unit]
    if min(cell)<.05 or not (1e-12<=metres<=1e6):
        raise ValueError("cell outside preflight scale or aspect ratio")
    if not isinstance(coverage_margin_m, Real) or isinstance(coverage_margin_m, (bool,np.bool_)):
        raise ValueError("coverage margin must be a real SI length")
    try:
        coverage_margin_m = float(coverage_margin_m)
    except (OverflowError, ValueError) as exc:
        raise ValueError("unrepresentable coverage margin") from exc
    if not np.isfinite(coverage_margin_m) or not 0<=coverage_margin_m<=metres:
        raise ValueError("nonnegative coverage margin no larger than maximum period")
    clearance=_PAD+coverage_margin_m/metres
    # Labels such as mm denote the exact decimal SI conversion of the binary64 input.
    exact_margin = Fraction(coverage_margin_m) / Fraction(str(LENGTH_FACTORS[length_unit]))
    if not isinstance(shifts,Mapping) or any(not isinstance(k,Integral) or isinstance(k,(bool,np.bool_)) or k not in graph.edges for k in shifts):
        raise ValueError("shift keys must be known integer edge IDs")
    xyz={}
    for k,n in graph.nodes.items():
        p=np.asarray(n.position,float)
        if p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>=box):
            raise ValueError("nodes must be inside the half-open cell")
        xyz[k]=p
    exact_box=tuple(Fraction(float(x)) for x in box)
    rows=[]
    for k,e in sorted(graph.edges.items()):
        if e.internal_points is not None and np.size(e.internal_points):
            raise ValueError("curves must be split explicitly")
        shift=tuple(shifts.get(k,(0,0,0)))
        if len(shift)!=3 or any(not isinstance(x,Integral) or isinstance(x,(bool,np.bool_)) or abs(int(x))>2 for x in shift):
            raise ValueError("expected integer image shifts in [-2,2]")
        shift=tuple(map(int,shift))
        if not isinstance(e.radius,Real) or isinstance(e.radius,(bool,np.bool_)):
            raise ValueError("expected real radius")
        r=float(e.radius)/scale
        a=xyz[e.node_i]/scale
        b=xyz[e.node_j]/scale+np.array(shift)*cell
        if not (10*_PAD<r<=.25*min(cell) and np.linalg.norm(b-a)>10*_PAD):
            raise ValueError("invalid or unresolved capsule size")
        rows.append((k,e.node_i,e.node_j,a,b,shift,r,float(e.radius)))

    def exact_end(node,image):
        return tuple(Fraction(float(x))+i*c for x,i,c in zip(xyz[node],image,exact_box))

    hits=[]
    covers={k:[] for k,*_ in rows}
    count=0
    exact_count=0

    def take_exact():
        nonlocal exact_count
        exact_count += 1
        if exact_count > _MAX_EXACT:
            raise ValueError("periodic exact-comparison budget exceeded")
    for i,(ki,ai,bi,a,b,si,r,raw_r) in enumerate(rows):
        for kj,aj,bj,c,d,sj,s,raw_s in rows[i:]:
            low=np.ceil((np.minimum(a,b)-np.maximum(c,d)-r-s-_PAD)/cell).astype(int)
            high=np.floor((np.maximum(a,b)-np.minimum(c,d)+r+s+_PAD)/cell).astype(int)
            for t in product(*(range(int(lo),int(hi)+1) for lo,hi in zip(low,high))):
                if ki==kj and t<=(0,0,0):
                    continue
                count+=1
                if count>_MAX_IMAGES:
                    raise ValueError("periodic candidate budget exceeded")
                shift=np.array(t)*cell
                v,w=c+shift,d+shift
                distance,p,q=segment_distance(a,b,v,w)
                gap=distance-r-s
                if gap>_PAD:
                    continue
                tj=tuple(x+y for x,y in zip(t,sj))
                left=((ai,(0,0,0)),(bi,si))
                right=((aj,t),(bj,tj))
                shared=set(left)&set(right)
                coincident=False
                if distance<=_PAD and ((
                    np.linalg.norm(a-v)<=_PAD and np.linalg.norm(b-w)<=_PAD
                ) or (
                    np.linalg.norm(a-w)<=_PAD and np.linalg.norm(b-v)<=_PAD
                )):
                    take_exact()
                    coincident={exact_end(*u) for u in left}=={exact_end(*u) for u in right}
                if coincident:
                    kind="coincident_chord"
                elif abs(gap)<=_PAD:
                    kind="near_tangent_unresolved"
                elif shared:
                    # Common lifted node is intended topology. Check for overlap
                    # outside a stated 2*(r+s) neighborhood on both centerlines.
                    joint=next(iter(shared))
                    x,y=(a,b) if left[0]==joint else (b,a)
                    z,w0=(v,w) if right[0]==joint else (w,v)
                    span1,span2=np.linalg.norm(y-x),np.linalg.norm(w0-z)
                    cutoff=2*(r+s)
                    if min(span1,span2)>cutoff:
                        residual=segment_distance(x+(y-x)*cutoff/span1,y,
                                                  z+(w0-z)*cutoff/span2,w0)[0]-r-s
                    else:
                        residual=np.inf
                    kind=("incident_overlap_beyond_joint" if residual < -_PAD else
                          "incident_near_joint_threshold" if residual <= _PAD else
                          "shared_endpoint_no_two_sided_overlap_detected")
                elif distance<=_PAD:
                    kind="nonincident_centerline_near_crossing"
                else:
                    kind="nonincident_capsule_overlap"
                hits.append(dict(edge_ids=(ki,kj),image=t,kind=kind,
                                 distance_m=float(distance*metres),
                                 capsule_gap_m=float(gap*metres)))
                # Self images cannot certify removability of a graph edge:
                # removal would remove *all* its copies.
                if ki!=kj:
                    for key,blocker,relative_image,aa,bb,cc,dd,margin in (
                        (ki,kj,t,a,b,v,w,s-r),(kj,ki,tuple(-m for m in t),v,w,a,b,r-s)
                    ):
                        interval=None
                        if coincident and coverage_margin_m==0 and (
                            raw_s>=raw_r if key==ki else raw_r>=raw_s
                        ):
                            interval=(0.,1.)
                        elif margin>clearance:
                            interval=_coverage_interval(aa,bb,cc,dd,margin-clearance)
                        if interval is not None:
                            covers[key].append((*interval,blocker,relative_image))
    edge_endpoints = {k: (i,j,shift,Fraction(radius))
                      for k,i,j,_,_,shift,_,radius in rows}

    def exact_edge(k,image):
        i,j,shift,radius=edge_endpoints[k]
        return exact_end(i,image), exact_end(j,tuple(x+y for x,y in zip(image,shift))), radius

    certified={}
    for key,intervals in covers.items():
        # Fast candidate union; an incomplete proposal is not an exposure result.
        end=0.
        for l,r,_,_ in sorted(intervals):
            if l>end:
                break
            end=max(end,r)
        if end!=1.:
            continue
        a,b,ra=exact_edge(key,(0,0,0))
        valid=[]
        end=Fraction(0)
        for l,r,blocker,image in sorted(intervals):
            l,r=Fraction(float(l)),Fraction(float(r))
            if l>end:
                break
            if r<=end:
                continue
            take_exact()
            c,d,rb=exact_edge(blocker,image)
            if _exact_ball_interval(a,b,c,d,l,r,rb-ra-exact_margin):
                valid.append((float(l),float(r),blocker,image))
                end=r
            if end==1:
                certified[key]=valid
                break
    return dict(hits=hits, certified_covered_edge_ids=list(certified), candidate_images=count,
                coverage_witnesses=certified, exact_checks=exact_count,
                clearance_comparison_pad_m=_PAD*metres, requested_coverage_margin_m=coverage_margin_m)


def main():
    """One wrapped seam crossing and one independently covered member."""
    import json

    points = [(0.8,0.4,0.3),(0.2,0.4,0.3),(0.05,0.2,0.3),(0.05,0.8,0.3)]
    points += [(0.2,0.55,0.6),(0.8,0.55,0.6),(0.55,0.55,0.6),(0.45,0.55,0.6)]
    graph = StructureGraph(dimension=3)
    nodes = [graph.add_node(p, merge=False) for p in points]
    edges = [graph.add_edge(nodes[i],nodes[j],radius=r)
             for i,j,r in [(0,1,.025),(2,3,.025),(4,6,.055),(7,5,.055),(4,5,.02)]]
    result = periodic_preflight(graph,[1.,1.,1.],{edges[0]:(1,0,0)},length_unit='mm')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
