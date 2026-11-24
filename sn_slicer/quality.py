"""The user's geometric priorities, shared by every machine-pose solver.

Nozzle height, body angle and TCP distance are soft lexicographic costs.
The full orientation sphere is admissible; collision, reach, source-position
fidelity and material support remain independent feasibility checks.
"""
import numpy as np


QUALITY_ORDER = ('negative_height_mm', 'body_angle_radians', 'tip_distance_mm',
                 'time_or_transform_count', 'transformation_count')


def normal_quality_limit(settings):
    """Full angular domain, not a user quality cap (angle() ranges 0..180)."""
    return 180.


def candidate_quality(candidate):
    """Golden geometry first; normal alignment breaks ties before speed.

    Removing a normal-angle rejection must not make a perpendicular nozzle
    equivalent to a normal-aligned nozzle when both attain upright geometry.
    The 1e-5 degree zero only absorbs acos/FK roundoff, not printable error.
    """
    preferred=getattr(candidate,'orientation_preference',None)
    error=float(candidate.orientation_error if preferred is None else preferred)
    error=0. if error<=1e-5 else error
    return (*candidate.score[:3],error,*candidate.score[3:])


def canonical_normal_preference(candidate,normal,actual_error):
    """Soft source-normal tie preference from a proven wrist endpoint family.

    Equivalent Euler windings have identical intended rigid matrices, while
    their reconstructed FK has last-bit sin/cos differences. Use those exact
    canonical matrices ONLY for this fourth, soft preference. All actual FK
    errors, three golden costs and physical/motion acceptance remain separate.
    """
    key=candidate.endpoint_key
    if (not isinstance(key,tuple) or len(key)!=3
            or not all(isinstance(k,bytes) and len(k)==72 for k in key[:2])):
        return actual_error
    from .math3d import angle
    bed=np.frombuffer(key[0],dtype=np.float64).reshape(3,3)
    head=np.frombuffer(key[1],dtype=np.float64).reshape(3,3)
    return angle(head[:,2],bed@normal)


def deposition_height(height, deviation_degrees):
    """Bounded bead-envelope proposal, never an angular rejection.

    Absolute projection treats reversal symmetrically; at grazing incidence
    saturate the proposed envelope at 3h instead of rejecting the posture.
    Actual volume, collision and chronological support still decide acceptance.
    """
    projection=abs(float(np.cos(np.deg2rad(deviation_degrees))))
    return height*min(3.,1/max(projection,1e-12))


def pose_quality(kinematics, pose, target, current):
    geometry = kinematics.components[kinematics.machine.tool].geometry
    length = max(geometry.height, geometry.size[2], 1.)
    error = pose.tip-np.asarray(target)
    body = error+length*pose.up
    negative = max(0., -float(body[2]))
    angle = float(np.arctan2(np.linalg.norm(body[:2]), max(float(body[2]), 0.)))
    distance = float(np.linalg.norm(error))
    # Only numerical zero is identified, independently of user tolerances.
    # No 0.001 mm / 0.0001 rad bins can trade real geometry against speed.
    negative = 0. if negative <= 1e-9 else negative
    angle = 0. if angle <= 1e-10 else angle
    distance = 0. if distance <= 1e-9 else distance
    changed = int(np.count_nonzero(abs(pose.q-np.asarray(current)) > 1e-4))
    return (negative, angle, distance, kinematics.time_score(current, pose.q), changed)


def batch_pose_quality(kin,joints,tips,ups,targets,current):
    """Same unrounded lexicographic quantities, with NumPy array algebra."""
    geometry=kin.components[kin.machine.tool].geometry
    error=tips-targets
    body=error+max(geometry.height,geometry.size[2],1.)*ups
    negative=np.maximum(0.,-body[:,2])
    angles=np.arctan2(np.linalg.norm(body[:,:2],axis=1),np.maximum(body[:,2],0.))
    distance=np.linalg.norm(error,axis=1)
    negative[negative<=1e-9]=0.;angles[angles<=1e-10]=0.;distance[distance<=1e-9]=0.
    delta=abs(joints-current)
    changed=delta>1e-4
    velocity=np.array([axis.speed or 40. for axis in kin.machine.axes])
    acceleration=np.array([axis.acceleration or 0. for axis in kin.machine.axes])
    setup=np.array([axis.setup_seconds for axis in kin.machine.axes])
    times=delta/velocity+setup
    selected=acceleration>0
    if selected.any():
        a=acceleration[selected];v=velocity[selected];d=delta[:,selected]
        times[:,selected]=np.where(d<v*v/a,2*np.sqrt(d/a),d/v+v/a)+setup[selected]
    times[delta<1e-7]=0.
    cost=times.max(axis=1)
    count=changed.sum(axis=1)
    unknown=np.array([axis.speed is None for axis in kin.machine.axes])
    fallback=(changed&unknown).any(axis=1)
    cost[fallback]=count[fallback]
    return np.column_stack((negative,angles,distance,cost,count))


def ideal_geometry(candidate):
    """Zero is an attained lower bound, not a heuristic quality threshold."""
    return tuple(candidate.score[:3]) == (0., 0., 0.)


def held_translation_is_local_optimum(kin, candidate, normal):
    """Prove dominance over the recognized nonrotary local analytic family.

    That family holds the current/home bed or current/home/identity head.
    Upright held heads all induce the SAME shortest normal alignment. A
    distinct upright home-bed alternative prevents this shortcut. With TCP
    on tool Z, all remaining upright choices have the same XYZ endpoint;
    changing Euler windings/head yaw cannot shorten that XYZ motion and adds
    rotary work. This is not a claim about an exhaustive continuous IK family.
    """
    if not kin.wrist_sequence or not ideal_geometry(candidate):return False
    if np.any(np.asarray(kin.machine.tcp)[:2]!=0):return False
    pose=candidate.pose;bed=pose.frames[kin.machine.bed][:3,:3]
    if (not np.allclose(pose.up,[0.,0.,1.],atol=1e-12,rtol=0)
            or not np.allclose(bed@normal,pose.up,atol=1e-12,rtol=0)):return False
    home=kin.forward(kin.home).frames[kin.machine.bed][:3,:3]
    home_upright=np.allclose(home@normal,[0.,0.,1.],atol=1e-12,rtol=0)
    return not home_upright or np.allclose(home,bed,atol=1e-12,rtol=0)


def deposition_mode_rank(candidate, selected_mode, rotary_requested, directly_interpolatable,
                         executed_rotary=None):
    """Rank feasible endpoints by geometry, then *executed* motion intent.

    The older score trusted the candidate's 'rotary' label even when its
    rotary joints were frozen. Actual joint displacement is supplied by the
    planner where available. Neither choice removes the alternate candidate;
    collisions, support, reach and actual interpolation still determine whether
    the preferred solution can be accepted.
    """
    values = candidate_quality(candidate)
    real_mode = selected_mode == 'rotary' and executed_rotary is not False
    mode_penalty = int(bool(rotary_requested) and not real_mode)
    return (not bool(directly_interpolatable), *values[:4], mode_penalty, *values[4:])
