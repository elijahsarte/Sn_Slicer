"""Physical-resolution path coalescence before motion search (original algorithm).

The original sampled polyline is the reference. A zero-length one-sided height
marker is a hard boundary. Only removable interior vertices are coalesced;
source/physical shape, normal, underside and local material distribution are
bounded independently. The caller sums the ORIGINAL extrusion integrals.
"""
import numpy as np
from .math3d import PATH_POSITION_EPSILON


def minimum_segment(settings):
    return float(getattr(settings, 'minimum_deposition_segment_mm', .005))


def _parameters(p, limit):
    d=p[-1]-p[0]; sq=float(d@d)
    if sq<=0: return None
    delta=p-p[0]; u=(delta@d)/sq
    # A local roundoff-sized reversal is admissible only when its complete
    # projected excursion and chord error are within the same physical bound.
    # The independent arc/chord test below still prohibits losing a real loop.
    slack=min(limit*.1/np.sqrt(sq), .005)
    if np.any(np.maximum.accumulate(u)-u>slack) or np.any(u < -slack) or np.any(u>1+slack):return None
    u=np.clip(u,0.,1.)
    err=float(np.linalg.norm(delta-u[:,None]*d,axis=1).max())
    return u if err<=limit else None


def compact_indices(points, source, normals, heights, amounts, settings, thickness, *, lengths=None, scales=None):
    """Return original vertex indices. Do not omit material or cross seams.

    Fast path: no short positive edge -> no work or copies of path data.
    All removed nodes are checked against the *final* replacement chord,
    not just a chain of pairwise approximations.
    """
    n=len(points)
    if lengths is None:lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    minimum=minimum_segment(settings)
    if n<3 or not np.any((lengths>0)&(lengths<minimum)):return np.arange(n)
    source_lengths=np.linalg.norm(np.diff(source,axis=0),axis=1)
    # A geometric zero with positive source arc or flow is not a marker.
    # Keep it for the existing collapse validator, which must reject it.
    hard=(lengths==0)|(source_lengths==0)
    chord_limit=min(float(settings.chord_tolerance)*.1,minimum*.25)
    height_limit=min(.03,thickness*.05)*.25
    normal_limit=2*np.sin(np.deg2rad(float(settings.orientation_tolerance)*.25)/2)
    arc=np.r_[0.,np.cumsum(lengths)]; src_arc=np.r_[0.,np.cumsum(source_lengths)]
    # Do not calculate tiny interval volume by subtracting large prefixes.
    def certified(a,b):
        if b<=a+1 or np.any(hard[a:b]):return False
        u=_parameters(points[a:b+1],chord_limit)
        v=_parameters(source[a:b+1],chord_limit)
        if u is None or v is None:return False
        # Arc length must stay within the existing 5% execution gate, with
        # tighter 0.5% allowance for this geometry simplification.
        for ar,xyz in ((arc,points),(src_arc,source)):
            span=ar[b]-ar[a]; chord=float(np.linalg.norm(xyz[b]-xyz[a]))
            if span<=0 or chord < span*.995:return False
        ni=(1-u[:,None])*normals[a]+u[:,None]*normals[b]
        norm=np.linalg.norm(ni,axis=1)
        if np.any(norm<1e-12):return False
        ni/=norm[:,None]
        if np.linalg.norm(ni-normals[a:b+1],axis=1).max()>normal_limit:return False
        if heights is not None:
            hi=(1-u)*heights[a]+u*heights[b]
            if np.max(np.abs(hi-heights[a:b+1]))>height_limit*.5:return False
            # Bound deviation of the original bead underside as well as top.
            expected=(1-u[:,None])*points[a]+u[:,None]*points[b]-ni*hi[:,None]
            real=points[a:b+1]-normals[a:b+1]*heights[a:b+1,None]
            if np.linalg.norm(expected-real,axis=1).max()>height_limit:return False
        flow=amounts[a:b]
        total=float(flow.sum())
        if total<=0 or np.any(flow<0):return False
        # The planned edge has the original integral; bound local material
        # relocation rather than assuming a varying Jacobian is constant.
        expected=u if scales is None or heights is None else (2*scales[a]*u+(scales[b]-scales[a])*u*u)/(scales[a]+scales[b])
        if np.max(np.abs(np.r_[0.,np.cumsum(flow)]-expected*total))>total*.02:return False
        return True

    keep=[]
    # Each zero-length boundary is a partition; never erase its two sides.
    starts=np.r_[0,np.flatnonzero(hard)+1]; stops=np.r_[np.flatnonzero(hard),n-1]
    for lo,hi in zip(starts,stops):
        lo,hi=int(lo),int(hi)
        stack=[]
        for i in range(lo,hi+1):
            stack.append(i)
            while len(stack)>=3:
                a,b,c=stack[-3:]
                if (np.linalg.norm(points[b]-points[a])>=minimum and
                        np.linalg.norm(points[c]-points[b])>=minimum):break
                if not certified(a,c):break
                del stack[-2]
        # A forward greedy merge can leave a tiny tail at a height marker
        # when the earlier long chord was accepted first. Try from the other
        # side too, always checking the ORIGINAL vertices, not the simplified
        # intermediate path. Never cross hard boundaries.
        if len(stack)>2:
            reverse=[]
            for i in reversed(stack):
                reverse.append(i)
                while len(reverse)>=3:
                    c,b,a=reverse[-3:]
                    if (np.linalg.norm(points[b]-points[a])>=minimum and
                            np.linalg.norm(points[c]-points[b])>=minimum):break
                    if not certified(a,c):break
                    del reverse[-2]
            stack=reverse[::-1]
        keep.extend(stack)
    return np.asarray(keep,dtype=int)


def localize_micro_intervals(points, source, normals, heights, amounts, base_amounts, source_lengths, settings, thickness):
    """Propose one-sided boundaries for spatially unresolvable field intervals.

    These are *not* pointwise height interpolations: the height transition is
    localized within a bounded physical AND source arc. Each side retains its
    own height/normal. The omitted interval's material is integrated into the
    two adjacent finite moves. Real finite-width transitions remain untouched.
    Returns (keep, anchors, amounts, base_amounts, source_lengths, certificates)
    or None. No motion, support, or collision decision is made here.
    """
    minimum=minimum_segment(settings)
    limit=min(minimum*.2,float(settings.chord_tolerance)*.025,
              float(settings.position_tolerance)*.025)
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    micro=np.flatnonzero(lengths<limit)
    if len(micro)==0 or heights is None:return None
    keep=np.ones(len(points),dtype=bool);anchors=[];records=[];receivers=set()
    normal_limit=2*np.sin(np.deg2rad(float(settings.orientation_tolerance)*.25)/2)
    height_limit=min(.03,thickness*.05)*.25
    new_amounts=amounts.copy();new_base=base_amounts.copy();new_source=source_lengths.copy()
    for ids in np.split(micro,np.flatnonzero(np.diff(micro)>1)+1):
        a,b=int(ids[0]),int(ids[-1]+1)
        if a==0 or b==len(points)-1 or not np.any(lengths[ids]>0):continue
        if a-1 in receivers or b in receivers:continue
        if np.any((lengths[ids]==0)&((source_lengths[ids]!=0)|(amounts[ids]!=0))):continue
        physical=float(lengths[ids].sum());chart=float(source_lengths[ids].sum())
        if max(physical,chart)>limit or min(lengths[a-1],lengths[b])<limit:continue
        if np.linalg.norm(normals[a:b+1]-normals[a],axis=1).max()>normal_limit:continue
        values=heights[a:b+1]
        # Do not erase a local peak, valley or alternating height feature.
        direction=1. if values[-1]>=values[0] else -1.
        ordered=direction*values
        if np.max(np.maximum.accumulate(ordered)-ordered)>height_limit:continue
        if np.max(ordered)>ordered[-1]+height_limit:continue
        markers=ids[(lengths[ids]==0)&(heights[ids]!=heights[ids+1])]
        if len(markers)>1:continue
        # Choose a spatially admissible anchor which can conserve material
        # on both adjacent strokes. The explicit marker is immutable; for an
        # unresolved monotone ramp the nearest feasible midpoint is preferred.
        if min(amounts[a-1],amounts[b])<=0 or np.any(amounts[ids]<0):continue
        cumulative_flow=np.r_[0.,np.cumsum(amounts[a:b])]
        distances=np.r_[0.,np.cumsum(lengths[a:b])]
        candidates=[int(markers[0])] if len(markers)==1 else list(a+np.argsort(abs(distances-physical*.5),kind='stable'))
        center=None
        for c in candidates:
            c=int(c)
            left=float(cumulative_flow[c-a]);right=float(cumulative_flow[-1]-left)
            if left>amounts[a-1]*.05 or right>amounts[b]*.05:continue
            # Moving either endpoint must not create another near-zero edge.
            # Restrict the relative chord change of each receiving move too.
            lengths_new=(np.linalg.norm(points[c]-points[a-1]),np.linalg.norm(points[b+1]-points[c]))
            if any(not .95*old<=new<=1.05*old for new,old in zip(lengths_new,(lengths[a-1],lengths[b]))):continue
            center=c;break
        if center is None:continue
        # Check the two replacement chords against every removed vertex;
        # no finite geometric feature can be displaced outside the bound.
        if max(np.linalg.norm(points[a:b+1]-points[center],axis=1).max(),
               np.linalg.norm(source[a:b+1]-source[center],axis=1).max())>limit:continue
        for values in (new_amounts,new_base,new_source):
            values[a-1]+=values[a:center].sum();values[b]+=values[center:b].sum();values[a:b]=0.
        keep[a+1:b]=False;anchors.append((a,b,center));receivers.update((a-1,b))
        records.append({'start_vertex':a,'end_vertex':b,'anchor_vertex':center,
                        'physical_arc_mm':physical,'source_arc_mm':chart,'spatial_limit_mm':limit,
                        'height_start_mm':float(heights[a]),'height_end_mm':float(heights[b]),
                        'filament_mm':left+right})
    if not records:return None
    indices=np.flatnonzero(keep)
    return (indices,anchors,np.add.reduceat(new_amounts,indices[:-1]),
            np.add.reduceat(new_base,indices[:-1]),np.add.reduceat(new_source,indices[:-1]),records)


def exact_straight_wall_indices(source, points, normals, scales, segment_length):
    """Retain markers and turns. Merge only constant-flow affine subchains."""
    keep = []
    for i in range(len(source)):
        keep.append(i)
        while len(keep) >= 3:
            a, b, c = keep[-3:]
            if not (scales[a] == scales[b] == scales[c]
                    and np.array_equal(normals[a], normals[b])
                    and np.array_equal(normals[b], normals[c])):
                break
            chord = source[c] - source[a]
            axis = np.argmax(np.abs(chord))
            if chord[axis] == 0:
                break
            u = (source[b, axis] - source[a, axis]) / chord[axis]
            if not 0 < u < 1:
                break
            for vertices in (source, points):
                delta = vertices[c] - vertices[a]
                if (np.linalg.norm(delta) > segment_length
                        or np.linalg.norm(vertices[b]-vertices[a]) <= PATH_POSITION_EPSILON
                        or np.linalg.norm(vertices[c]-vertices[b]) <= PATH_POSITION_EPSILON
                        or not np.array_equal(vertices[b], vertices[a] + u * delta)):
                    break
            else:
                keep.pop(-2)
                continue
            break
    return np.asarray(keep, dtype=int)
