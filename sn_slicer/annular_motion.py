"""Contour-level spindle selection for coplanar, winding build normals.

The spindle is inferred from the path and actual FK, never a joint letter.
Only arrival proposals are changed. Ordinary chronological motion gates stay
in force, including recovery when no physically admissible spindle exists.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .math3d import unit, angle
from .rotary_heading import bed_turn_axes, endpoint


def normal_orbit(normals, tolerance, *, axis_hint=None):
    n=np.asarray(normals,float)
    if len(n)<2:return None
    if axis_hint is None:
        if len(n)<3:return None
        _,s,v=np.linalg.svd(n,full_matrices=False)
        if s[1]<s[0]*.015:return None
        axis=unit(v[-1])
    else:
        # A chart-derived axis remains defined on short arcs and axial
        # strokes. Still verify every actual physical normal against it.
        axis=np.asarray(axis_hint,float)
        if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-10:return None
        axis=unit(axis)
    err=np.max(abs(n@axis))
    if err>min(1e-5,np.sin(np.deg2rad(tolerance*.1))):return None
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    angles=np.r_[0.,np.cumsum(np.arctan2(np.cross(n[:-1],n[1:])@axis,np.einsum('ij,ij->i',n[:-1],n[1:])))]
    if axis_hint is None and np.ptp(angles)<np.deg2rad(8.):return None
    return axis,angles


def spindle_seeds(kin, points, normals, current, settings, audit, *, rotary=False, tangent=None, axis_hint=None):
    """Find an upright arrival with enough winding for the entire contour.

    The full signed angle range is checked, including backtracking on an
    island boundary. FK proves that the selected axis is the actual spindle.
    A non-extruding arrival may use an equivalent winding; deposition never
    jumps a turn. All joints obey limits and no arm orientation is changed
    during the proposed single-axis continuation.
    """
    fit=normal_orbit(normals,settings.orientation_tolerance,axis_hint=axis_hint)
    if fit is None:return
    axis,theta=fit;n0=normals[0];p0=points[0]
    circum=unit(np.cross(axis,n0))
    # Arrival orientation uses a circumferential reference even if this wall
    # starts with an axial segment. Exact heading is still checked if required.
    heading=circum if not rotary else np.asarray(tangent,float)
    proposals=[];seen=set()
    current=np.asarray(current,float)
    def starts():
        # At successive disconnected islands, retain a previously attained
        # upright spindle orientation by changing just its angle. This also
        # works on a constant-normal two-point stroke and does not rely on
        # the numerical IK solver choosing the same Euler basin again.
        if not rotary and axis_hint is not None:
            pose=kin.forward(current);bed=pose.frames[kin.machine.bed][:3,:3]
            if np.linalg.norm(pose.up-[0.,0.,1.])<=1e-8:
                ncur=unit(bed.T@pose.up)
                for i,period in bed_turn_axes(kin):
                    pos=min(period/4,kin.maximum[i]-current[i]);neg=min(period/4,current[i]-kin.minimum[i]);step=pos if pos>=neg else -neg
                    if abs(step)<1e-5:continue
                    probe=current.copy();probe[i]+=step;turned=kin.forward(probe)
                    w=Rotation.from_matrix(turned.frames[kin.machine.bed][:3,:3]@bed.T).as_rotvec()/step
                    rate=float(np.linalg.norm(w))
                    if rate<1e-12 or abs(rate-2*np.pi/period)>1e-8 or np.linalg.norm(turned.up-pose.up)>1e-8:continue
                    dot=float((bed.T@(w/rate))@axis)
                    if abs(dot)<1-1e-8 or abs(ncur@axis)>1e-8:continue
                    turn=math.atan2(float(axis@np.cross(n0,ncur)),float(n0@ncur))/(rate*dot)
                    low=math.ceil((kin.minimum[i]-current[i]-turn)/period-1e-10)
                    high=math.floor((kin.maximum[i]-current[i]-turn)/period+1e-10)
                    for k in sorted(range(low,high+1),key=lambda k:abs(turn+k*period)):
                        seed=current.copy();seed[i]=np.clip(seed[i]+turn+k*period,kin.minimum[i],kin.maximum[i]);audit.checkpoint()
                        c=endpoint(kin,p0,n0,heading,seed,current,settings,strict=False)
                        if c is not None:yield c
        for h in (heading,-heading) if not rotary else (heading,):
            yield from kin.generic_ik.upright_arrival_candidates(p0,n0,h,current,settings,audit,rotary=True)
    for c in starts():
        q=c.pose.q;bed=c.pose.frames[kin.machine.bed][:3,:3]
        for i,period in bed_turn_axes(kin):
            positive=min(period/4,kin.maximum[i]-q[i]);negative=min(period/4,q[i]-kin.minimum[i]);step=positive if positive>=negative else -negative
            if abs(step)<1e-5:continue
            probe=q.copy();probe[i]+=step;pose=kin.forward(probe)
            w=Rotation.from_matrix(pose.frames[kin.machine.bed][:3,:3]@bed.T).as_rotvec()/step
            rate=float(np.linalg.norm(w))
            if abs(rate-2*np.pi/period)>1e-8 or rate<1e-12 or np.linalg.norm(pose.up-c.pose.up)>1e-8:continue
            local=bed.T@(w/rate);dot=float(local@axis)
            if abs(dot)<1-1e-8:continue
            delta=-theta/(rate*dot)
            lo=math.ceil((kin.minimum[i]-q[i]-float(delta.min()))/period-1e-10)
            hi=math.floor((kin.maximum[i]-q[i]-float(delta.max()))/period+1e-10)
            for k in range(lo,hi+1):
                seed=q.copy();seed[i]=np.clip(q[i]+k*period,kin.minimum[i],kin.maximum[i]);key=(i,seed.tobytes())
                if key in seen:continue
                seen.add(key)
                entry=endpoint(kin,p0,n0,heading,seed,current,settings,strict=rotary)
                if entry is None:continue
                # Check sampled endpoints with actual affine placement.
                # This is not a swept-collision or support certificate.
                ok=True
                for j in np.unique(np.linspace(0,len(points)-1,min(13,len(points))).astype(int)):
                    audit.checkpoint();trial=seed.copy();trial[i]+=delta[j]
                    h_j=unit(np.cross(axis,normals[j]))
                    end=endpoint(kin,points[j],normals[j],h_j,trial,entry.pose.q,settings,strict=False)
                    if end is None:ok=False;break
                if ok:
                    unchanged=np.all(np.abs((entry.pose.q-current)[kin.rotary & (np.arange(len(current))!=i)])<=1e-7)
                    # Golden geometry comes first; equivalent exact-normal
                    # spindle solutions prefer keeping the other rotary axes.
                    rank=(*entry.score[:3],0. if entry.orientation_error<=1e-5 else entry.orientation_error,not unchanged,*entry.score[3:])
                    proposals.append((rank,entry,i,delta))
    for _,c,i,d in sorted(proposals,key=lambda row:row[0]):yield c,i,d
