"""Curvature-driven bed rotation, not a circle fit or a fixed axis name.

An exclusive bed joint with one rigid rotation can turn a planar contour's
relative heading about its build normal. The affine translation family then
places the TCP on the original point. Every proposed joint-linear bead still
passes the ordinary planner's interpolation, support and collision gates.
"""
import math
from collections import OrderedDict
import numpy as np
from .math3d import angle, transform_points, unit
from .quality import pose_quality, ideal_geometry
from .kinematics import Candidate


def bed_turn_axes(kin):
    """Single fixed-axis affine rotations exclusive to the bed ancestry.

    A mathematical period need not fit within joint limits. A limited tilt
    axis can become the effective heading axis after another bed rotation.
    Keep the generic IK full-winding certificate separate: every proposed
    actual joint coordinate below still obeys the configured range.
    """
    ik=kin.generic_ik
    if not hasattr(ik,'_bed_turn_axis_certificate'):
        tool=set(i for i,_ in ik._endpoint_steps[kin.machine.tool] if i is not None)
        bed=set(i for i,_ in ik._endpoint_steps[kin.machine.bed] if i is not None)
        axes=[]
        for i in sorted(bed-tool):
            if not kin.rotary[i] or i not in kin._single_rotation:continue
            op=kin.machine.axes[i].transforms[0]
            coeff=ik._affine_expression(op.amount)
            if coeff is None or not np.isfinite(coeff).all() or coeff[0]==0.:continue
            period=360./abs(coeff[0])
            if np.isfinite(period) and period>0. and kin.maximum[i]>kin.minimum[i]:
                axes.append((i,period))
        ik._bed_turn_axis_certificate=tuple(axes)
    return ik._bed_turn_axis_certificate


def signed_turn(a,b,n):
    return math.degrees(math.atan2(float(n@np.cross(a,b)),float(a@b)))


def turn_seeds(kin, normal, tangent, current, *, arrival=False, adaptive=False):
    """Propose nearest continuous yaw and, for travel only, equivalent windings.

    With exactly one fixed-axis rotation on an exclusive bed chain, a
    nonzero in-range rotation of at most a quarter turn preserving the
    relative tool normal proves the rotation axis is parallel to that normal.
    Other topologies remain on ordinary IK.
    """
    q=np.asarray(current,float); n=unit(normal); t=np.asarray(tangent,float)
    t=t-n*(n@t)
    if np.linalg.norm(t)<1e-10:return
    t=unit(t)
    pose=kin.forward(q); bed=pose.frames[kin.machine.bed][:3,:3]
    head=pose.frames[kin.machine.tool][:3,:3]
    if np.linalg.norm(bed.T@pose.up-n)>1e-8 or np.linalg.norm(pose.up-[0.,0.,1.])>1e-8:return
    heading=unit(bed.T@head@kin.tool_tangent)
    if abs(heading@n)>1e-8:return
    desired=signed_turn(heading,t,n)
    ik=kin.generic_ik
    cache=getattr(ik,'_bed_yaw_rate_cache',None)
    if cache is None:cache=ik._bed_yaw_rate_cache=OrderedDict()
    for i,period in bed_turn_axes(kin):
        # A single exclusive rigid rotation has a constant angular axis. Its
        # direction is unchanged by this same joint or any pure translation;
        # other orientation coordinates and the required normal key the proof.
        key=(i,n.tobytes(),tuple(float(q[j]) for j in sorted(ik.orientation_axes) if j!=i))
        rate=cache.get(key)
        if rate is None:
            # Probe the largest available rotation up to 90 degrees,
            # including bounded joints with less than a quarter-turn range.
            positive=min(period/4,max(0.,kin.maximum[i]-q[i]))
            negative=min(period/4,max(0.,q[i]-kin.minimum[i]))
            sample=positive if positive>=negative else -negative
            expected=abs(sample)*360./period
            if expected<1e-4:continue  # unreliable directional witness
            probe=q.copy();probe[i]+=sample
            p=kin.forward(probe); b=p.frames[kin.machine.bed][:3,:3]; h=p.frames[kin.machine.tool][:3,:3]
            if np.linalg.norm(b.T@p.up-n)>1e-8 or np.linalg.norm(p.up-pose.up)>1e-8:continue
            rotation=signed_turn(heading,unit(b.T@h@kin.tool_tangent),n)
            if abs(abs(rotation)-expected)>1e-5:continue
            # The affine angle expression certifies the magnitude; FK
            # determines the sign and whether the normal is invariant.
            rate=math.copysign(360./period,rotation/sample)
            cache[key]=rate
            if len(cache)>64:cache.popitem(last=False)
        else:cache.move_to_end(key)
        delta=desired/rate
        # Avoid a whole revolution during an extrusion. Windings are
        # candidates only for a checked, non-extruding arrival.
        if arrival:
            low=math.ceil((kin.minimum[i]-q[i]-delta)/period-1e-12)
            high=math.floor((kin.maximum[i]-q[i]-delta)/period+1e-12)
            ks=sorted(range(low,high+1),key=lambda k:abs(delta+k*period))
            for k in ks:
                seed=q.copy();seed[i]=np.clip(q[i]+delta+k*period,kin.minimum[i],kin.maximum[i]);yield seed,i,desired
        else:
            # Smaller turns still trace the actual curved path. An exact
            # heading is preferred; partial heading is allowed only when the
            # existing profile permits free-heading fallback. No rotation is
            # manufactured for a zero-turn, collinear edge.
            if abs(delta)<=1e-7:
                yield q.copy(),i,desired
                continue
            fractions=(1.,.5,.25,.125,.0625)
            if adaptive:
                # Include the continuous joint-limit boundary even when it is
                # smaller than every pre-existing fractional turn.
                cap=(kin.maximum[i]-q[i])/delta if delta>0 else (kin.minimum[i]-q[i])/delta
                if 0.<cap<1.:
                    fractions=tuple(sorted(set([*fractions,cap]),reverse=True))
            for fraction in fractions:
                seed=q.copy();seed[i]+=delta*fraction
                if kin.minimum[i]<=seed[i]<=kin.maximum[i]:yield seed,i,desired


def fixed_world_translation_inverse(ik):
    """Compile a constant world TCP-minus-bed translation Jacobian if proven.

    A coordinate translation contributes the upstream rotation times its unit
    column. Later rotations never change that displacement. For a shared
    joint the two endpoint contributions cancel. Any variable upstream
    rotation invalidates this certificate; the ordinary affine solver remains.
    """
    active=tuple(i for i in ik._plans[False][1] if i in ik.affine_translation_axes)
    if not active or any(i not in ik._endpoint_coordinate_columns for i in active):return None
    cols=np.zeros((3,len(active)))
    for endpoint,sign in ((ik.machine.tool,1.),(ik.machine.bed,-1.)):
        R=np.eye(3); invariant=True
        for i,const in ik._endpoint_steps[endpoint]:
            if i in active:
                if not invariant:return None
                cols[:,active.index(i)]+=sign*R[:,ik._endpoint_coordinate_columns[i]]
            if const is not None:R=R@const[:3,:3]
            elif i in ik.orientation_axes:invariant=False
    if np.linalg.matrix_rank(cols)<3:return None
    return np.asarray(active),np.linalg.pinv(cols,rcond=1e-12)


def endpoint(kin, point, normal, tangent, seed, current, settings, *, strict, local_normal=False):
    """Use constant affine columns when available; verify actual FK either way."""
    n=unit(normal)
    projected=np.asarray(tangent)-n*np.dot(n,tangent)
    if np.linalg.norm(projected)<=1e-10:return None
    t=unit(projected)
    ik=kin.generic_ik
    if not hasattr(ik,'_yaw_translation_inverse'):
        ik._yaw_translation_inverse=fixed_world_translation_inverse(ik)
    certificate=ik._yaw_translation_inverse
    if certificate is None:
        result=ik.affine_continuation(point,n,t,seed,settings,rotary=strict)
        if result is None:return None
        pose=result.pose
    else:
        indices,inverse=certificate
        pose=kin.forward(seed); bed=pose.frames[kin.machine.bed]
        q=seed.copy(); q[indices]+=inverse@(transform_points(bed,point)-pose.tip)
        if np.any(q<kin.minimum-1e-9) or np.any(q>kin.maximum+1e-9):return None
        pose=kin.forward(np.clip(q,kin.minimum,kin.maximum))
    bed=pose.frames[kin.machine.bed]; target=transform_points(bed,point)
    pos=float(np.linalg.norm(pose.tip-target)); normal_error=angle(pose.up,bed[:3,:3]@normal)
    heading=pose.frames[kin.machine.tool][:3,:3]@kin.tool_tangent
    heading_error=angle(heading,bed[:3,:3]@t)
    if pos>settings.position_tolerance or normal_error>settings.orientation_tolerance:return None
    if strict and heading_error>settings.orientation_tolerance:return None
    c=Candidate(pose,pose_quality(kin,pose,target,current),pos,normal_error,heading_error,strict)
    return c if ideal_geometry(c) and (local_normal or normal_error<=1e-5) else None


def arrival_candidates(kin,point,normal,tangent,current,settings):
    for seed,_,_ in turn_seeds(kin,normal,tangent,current,arrival=True):
        c=endpoint(kin,point,normal,tangent,seed,current,settings,strict=True)
        if c is not None:yield c


def follows_sampled_heading(kin,candidate,lookahead,settings):
    """Cheap sampled winding lookahead; absence is not global infeasibility."""
    q=candidate.pose.q
    for point,normal,tangent in lookahead or ():
        seeds=turn_seeds(kin,normal,tangent,q,arrival=False)
        # A zero turn is allowed; a fractional turn is not an exact heading
        # certificate for lookahead. Test unchanged pose and exact candidates.
        c=endpoint(kin,point,normal,tangent,q,q,settings,strict=True)
        if c is None:
            for seed,_,_ in seeds:
                c=endpoint(kin,point,normal,tangent,seed,q,settings,strict=True)
                if c is not None:break
        if c is None:return False
        q=c.pose.q
    return True


def deposition_candidates(planner, point, normal, tangent):
    kin=planner.kinematics;settings=planner.settings
    adaptive=settings.instruction_shortcut_version>=8
    if not adaptive:
        for seed,_,_ in turn_seeds(kin,normal,tangent,planner.q):
            c=endpoint(kin,point,normal,tangent,seed,planner.q,settings,strict=True)
            if c is None and settings.allow_planar_fallback:
                c=endpoint(kin,point,normal,tangent,seed,planner.q,settings,strict=False)
            if c is not None and planner._candidate_direct_interpolation_ok(c,point):
                yield c
        return
    q=np.asarray(planner.q).copy()
    last={}
    def tested(seed):
        c=endpoint(kin,point,normal,tangent,seed,q,settings,strict=True)
        if c is None and settings.allow_planar_fallback:
            c=endpoint(kin,point,normal,tangent,seed,q,settings,strict=False)
        return c if c is not None and planner._candidate_direct_interpolation_ok(c,point) else None
    for seed,i,_ in turn_seeds(kin,normal,tangent,q,adaptive=adaptive):
        c=tested(seed)
        last[i]=(float(seed[i]-q[i]),c is not None)
        if c is not None:
            yield c
    # The original finite list could abandon a short curved edge just above
    # the length-relative tolerance. Refine below its last positive turn.
    # This is a bounded proposal search, not a monotonicity/global-feasibility
    # proof; every yielded endpoint still passes the full physical planner.
    for i,(delta,accepted) in last.items():
        if abs(delta)<=1e-7:
            continue
        def at(fraction):
            seed=q.copy();seed[i]+=delta*fraction
            if abs(seed[i]-q[i])<=1e-7:
                return None
            return tested(seed)
        if accepted:
            # Earlier geometric proposals could have failed physical checks.
            # Try a few smaller turns before returning to ordinary recovery.
            for fraction in (.5,.25,.125):
                c=at(fraction)
                if c is not None:yield c
            continue
        upper=1.; lower=0.; best=None
        for j in range(1,13):
            fraction=2.**(-j)
            if abs(delta*fraction)<=1e-7:break
            c=at(fraction)
            if c is not None:
                lower,best=fraction,c;break
            upper=fraction
        if best is None:continue
        # Retain a witnessed feasible endpoint on every refinement, even if
        # numerical or heading feasibility is not monotone over the bracket.
        for _ in range(6):
            middle=(lower+upper)/2
            c=at(middle)
            if c is None:upper=middle
            else:lower,best=middle,c
        yield best
        # The maximum tested turn need not also be collision-clear. Keep
        # the smaller witnessed direction available without widening limits.
        c=at(lower*.5)
        if c is not None:yield c




def local_bed_turn_candidates(planner, point, normal, tangent, *, rotary=True):
    """Prefer a physically available single bed axis on an individual edge.

    A fixed upright head and exclusive bed joint give one physical world
    rotation axis. Solve the angular least-squares alignment of the nominal
    normal and (when requested) the projected heading about that axis. The
    actual endpoint and full sampled motion must still pass the ordinary
    fidelity, collision and support gates. This includes nearly vertical
    axes at tilted bed postures, without requiring globally constant normals
    or a full joint revolution. Free-heading strokes only turn to improve
    the normal; no arbitrary yaw is forced on straight/faceted paths.
    """
    from scipy.spatial.transform import Rotation
    kin=planner.kinematics; settings=planner.settings
    q=np.asarray(planner.q,dtype=float)
    pose=kin.forward(q)
    if np.linalg.norm(pose.up-[0.,0.,1.])>1e-8:return
    bed=pose.frames[kin.machine.bed][:3,:3]
    actual=unit(bed.T@pose.up)
    start_normal=getattr(planner,'_target_start_normal',None)
    if start_normal is None:start_normal=normal
    if angle(actual,start_normal)>settings.orientation_tolerance+1e-8:return
    n=unit(normal); projected=np.asarray(tangent)-n*np.dot(n,tangent)
    if np.linalg.norm(projected)<1e-10:return
    desired=bed@unit(projected)
    heading=pose.frames[kin.machine.tool][:3,:3]@kin.tool_tangent
    old_normal_error=angle(actual,n)
    if not rotary and old_normal_error<=1e-5:return
    # Exclusive fixed-axis bed rotation leaves the world tool frame fixed.
    # A fixed axis solves alignment exactly in the plane perpendicular to
    # itself; the parallel components are constant and checked at endpoint.
    pairs=[(bed@n,pose.up)]
    if rotary:pairs.append((desired,heading))
    proposals=[]
    for i,period in bed_turn_axes(kin):
        positive=min(period/4,max(0.,kin.maximum[i]-q[i]))
        negative=min(period/4,max(0.,q[i]-kin.minimum[i]))
        step=positive if positive>=negative else -negative
        if abs(step)*360./period<1e-4:continue
        probe=q.copy();probe[i]+=step
        moved=kin.forward(probe)
        if np.linalg.norm(moved.up-pose.up)>1e-8:continue
        r=Rotation.from_matrix(moved.frames[kin.machine.bed][:3,:3]@bed.T).as_rotvec()/step
        rate=float(np.linalg.norm(r))
        if abs(rate-2*np.pi/period)>1e-8*max(1.,rate):continue
        axis=r/rate
        inclination=angle(axis,pose.up)
        inclination=min(inclination,180.-inclination)
        sine=cosine=0.
        for v,target in pairs:
            a=v-axis*np.dot(axis,v);b=target-axis*np.dot(axis,target)
            sine+=float(axis@np.cross(a,b));cosine+=float(a@b)
        if math.hypot(sine,cosine)<1e-12:continue
        delta=math.atan2(sine,cosine)/rate
        if abs(delta)<=1e-7:continue  # no artificial turn on straight motion
        cap=(kin.maximum[i]-q[i])/delta if delta>0 else (kin.minimum[i]-q[i])/delta
        if cap<=0:continue
        fractions=sorted({f for f in (1.,.5,.25,.125,.0625,min(1.,cap)) if 0<f<=cap+1e-12},reverse=True)
        proposals.append((inclination,i,delta,fractions))
    # For true heading-following the effective upright turning axis is the
    # preferred single-joint family. Other bed axes remain available for
    # changing normals; the nozzle need not tilt to follow them.
    spindle=getattr(planner,'_annular_spindle_axis',None)
    for _,i,delta,fractions in sorted(proposals,key=lambda r:(r[1]!=spindle,r[0],r[1])):
        for fraction in fractions:
            seed=q.copy();seed[i]=np.clip(q[i]+delta*fraction,kin.minimum[i],kin.maximum[i])
            if abs(seed[i]-q[i])<=1e-7:continue
            c=endpoint(kin,point,normal,tangent,seed,q,settings,strict=rotary,local_normal=True)
            if c is None:continue
            if not rotary and c.orientation_error>=old_normal_error-1e-6:continue
            changed=np.flatnonzero(kin.rotary & (np.abs(c.pose.q-q)>1e-7))
            if len(changed)!=1 or changed[0]!=i:continue
            if planner._candidate_direct_interpolation_ok(c,point):yield c
