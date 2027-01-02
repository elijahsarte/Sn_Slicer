"""Tolerance-bounded analytic circles for intended smooth planar contours.

New code using SciPy circle fitting. This is geometry planning, not a comparison
metric; the independent simulator still executes only actual joints and E.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .math3d import angle, transform_points, unit
from .audit import PlanningError


def fit_circle(points,tolerance,max_chord_error=None):
    points=np.asarray(points,float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<17 or not np.isfinite(points).all()
            or not np.isfinite(tolerance) or tolerance<=0
            or np.linalg.norm(points[0]-points[-1])>1e-8 or np.ptp(points[:,2])>1e-10):return None
    xy=points[:-1,:2];center=xy.mean(axis=0);radius=float(np.linalg.norm(xy-center,axis=1).mean())
    if radius<=tolerance*10:return None
    result=least_squares(lambda v:np.linalg.norm(xy-v[:2],axis=1)-v[2],np.r_[center,radius],max_nfev=30,
                         ftol=1e-10,xtol=1e-10,gtol=1e-10)
    if not result.success or result.x[2]<=0:return None
    # Bound the ENTIRE input polygon, not just its vertices. A coarse inscribed
    # polygon has vertices exactly on a circle but may have a large edge sag.
    a=points[:-1,:2]-result.x[:2];b=points[1:,:2]-result.x[:2];edge=b-a
    squared=np.einsum('ij,ij->i',edge,edge)
    if np.any(squared<=1e-24):return None
    u=np.clip(-np.einsum('ij,ij->i',a,edge)/squared,0,1)
    minimum=np.linalg.norm(a+u[:,None]*edge,axis=1)
    residual=float(max(np.abs(result.fun).max(),np.abs(minimum-result.x[2]).max()))
    if residual>tolerance:return None
    theta=np.unwrap(np.arctan2(points[:,1]-result.x[1],points[:,0]-result.x[0]))
    difference=np.diff(theta);direction=float(np.sign(theta[-1]-theta[0]))
    if not direction or np.any(direction*difference<-1e-8) or abs(abs(theta[-1]-theta[0])-2*np.pi)>1e-5:return None
    spans=4
    if max_chord_error is not None:
        if not np.isfinite(max_chord_error) or max_chord_error<=0:return None
        step=2*np.arccos(1-min(max_chord_error/result.x[2],1.))
        spans=max(4,int(np.ceil(2*np.pi/step)))
        if spans>4096:return None
    angles=np.linspace(theta[0],theta[0]+direction*2*np.pi,spans+1)
    anchors=np.c_[result.x[0]+result.x[2]*np.cos(angles),result.x[1]+result.x[2]*np.sin(angles),np.full(len(angles),points[0,2])]
    anchors[-1]=anchors[0]
    return anchors,{'center':[float(result.x[0]),float(result.x[1]),float(points[0,2])],
                    'radius':float(result.x[2]),'direction':direction,'fit_error_mm':residual,
                    'source_points':len(points),'spans':spans,'maximum_chord_error_mm':max_chord_error,
                    'fitted_by':'scipy.optimize.least_squares'}


def circle_interpolator(start, end, curve):
    """Prepare the signed arc once for scalar samples of a fixed source span."""
    center=curve['center'];normal=curve['normal'];radius=curve['radius']
    a=np.asarray(start)-center;b=np.asarray(end)-center
    a-=normal*np.dot(a,normal);b-=normal*np.dot(b,normal)
    a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    theta=np.arctan2(np.dot(normal,np.cross(a,b)),np.dot(a,b))
    # Every source span is at most a quarter turn; subdivisions retain that
    # signed short arc, never introduce an extra winding.
    transverse = np.cross(normal, a)

    def interpolate(fraction):
        return center+radius*(a*np.cos(fraction*theta)+transverse*np.sin(fraction*theta))

    return interpolate


def circle_fraction(start, end, fraction, curve):
    return circle_interpolator(start, end, curve)(fraction)


def subdivision_tangent(curve, midpoint, held, target):
    """Preserve the source derivative regardless of any preceding air turn."""
    if curve is not None:
        radial = midpoint - curve['center']
        return unit(np.cross(curve['normal'], radial)) * curve['direction']
    blend = held + target
    return unit(blend) if np.linalg.norm(blend) > 1e-8 else target


def circle_length(start,end,curve):
    a=np.asarray(start)-curve['center'];b=np.asarray(end)-curve['center']
    angle=np.arctan2(abs(np.dot(curve['normal'],np.cross(a,b))),np.dot(a,b))
    return float(curve['radius']*angle)


def affine_arc_gap_exceeded(curve, start, end, limit):
    """Necessary midpoint test independent of joint coordinates."""
    if not np.isfinite(limit) or limit < 0:
        return False
    midpoint = circle_fraction(start, end, .5, curve)
    gap = float(np.linalg.norm(midpoint - .5 * (start + end)))
    scale = max(1., float(np.max(np.abs(midpoint))), float(curve['radius']))
    return bool(np.isfinite(gap) and gap > 2 * limit + max(1e-9, 64 * np.finfo(float).eps * scale))


def affine_arc_excluded(curve, start, end, limit, start_q, end_q, affine_axes):
    """Necessary midpoint test for an aligned, purely affine translation.

    An admissible line has each endpoint within limit of its source.
    Its midpoint is therefore within limit of the source chord midpoint.
    It also has to be within limit of the source arc midpoint.
    """
    if not np.isfinite(limit) or limit < 0:
        return False
    if any(i not in affine_axes for i in np.flatnonzero(start_q != end_q)):
        return False
    return affine_arc_gap_exceeded(curve, start, end, limit)


def _harmonic_bound(errors):
    """Uniform error bound for a + b*cos(t) + c*sin(t) from four quadrants."""
    offset = (errors[0]+errors[2])/2
    cosine = (errors[0]-errors[2])/2
    sine = (errors[1]-errors[3])/2
    return np.linalg.norm(offset) + np.linalg.norm(np.column_stack((cosine, sine)), ord=2)


@dataclass
class JointCircle:
    start: np.ndarray
    axis: int
    turn: float
    arrival: list

    def candidate(self, kin, fraction, point, normal, tangent, current):
        from .kinematics import Candidate
        from .quality import pose_quality
        q = self.start.copy()
        q[self.axis] += fraction*self.turn
        pose = kin.forward(q)
        bed = pose.frames[kin.machine.bed]
        target = transform_points(bed, point)
        heading = pose.frames[kin.machine.tool][:3, :3] @ kin.tool_tangent
        return Candidate(pose, pose_quality(kin, pose, target, current),
                         float(np.linalg.norm(pose.tip-target)), angle(pose.up, bed[:3, :3]@normal),
                         angle(heading, bed[:3, :3]@tangent), True)


def joint_circle(planner, center, normal, start, direction, fit_error):
    """Find a full, in-bounds winding of one configured joint about this contour.

    With one affine rotation between rigid constant frames, each Cartesian
    coordinate, normal and heading is a first harmonic of the joint angle.
    This bound only proposes the winding. Every actual move still goes through
    ordinary collision, support, FK interpolation and flow validation.
    """
    kin, settings = planner.kinematics, planner.settings
    if not kin.generic_ik.single_turn_periods:
        return None
    radial = start-center
    side = direction*np.cross(normal, radial)
    points = center + np.array([radial, side, -radial, -side])
    tangents = unit([side, -radial, -side, radial])
    angular_tolerance = 2*np.sin(np.deg2rad(settings.orientation_tolerance)/2)
    positional_tolerance = min(settings.position_tolerance, settings.chord_tolerance-fit_error)
    for upright in (True, False):
        seed = kin.generic_ik.rotary_orientation_continuation(
            start, normal, tangents[0], planner.q, settings, rotary=True, upright=upright)
        if seed is None:
            continue
        for axis, period in kin.generic_ik.single_turn_periods.items():
            for turn in (period, -period):
                planner.audit.checkpoint()
                initial = seed.pose.q[axis]
                lower = int(np.ceil((kin.minimum[axis]-min(turn, 0.)-initial)/period))
                upper = int(np.floor((kin.maximum[axis]-max(turn, 0.)-initial)/period))
                if lower > upper:
                    continue
                nearest = int(np.clip(np.rint((planner.q[axis]-initial)/period), lower, upper))
                # Equivalent starts can require different ingress motion near a joint limit.
                for winding in dict.fromkeys((nearest, lower, upper)):
                    first = seed.pose.q.copy()
                    first[axis] += winding*period
                    if min(first[axis],first[axis]+turn) < kin.minimum[axis] or max(first[axis],first[axis]+turn) > kin.maximum[axis]:
                        continue
                    q = np.tile(first, (4, 1))
                    q[:, axis] += turn*np.arange(4)/4
                    actual, normals = kin.part_poses(q)
                    if (_harmonic_bound(actual-points) > positional_tolerance
                            or _harmonic_bound(normals-normal) > angular_tolerance):
                        break
                    headings = []
                    for joints in q:
                        frames = kin.forward(joints).frames
                        headings.append(frames[kin.machine.bed][:3,:3].T @ frames[kin.machine.tool][:3,:3] @ kin.tool_tangent)
                    if _harmonic_bound(np.asarray(headings)-tangents) > angular_tolerance:
                        break
                    pose = kin.forward(first)
                    if planner.world.check_pose(pose, start).clear:
                        arrival = planner._travel_routes(first, start, normal)
                        if arrival is not None:
                            return JointCircle(first, axis, turn, arrival)
    return None


def best_joint_circle(planner, anchors, arc, to_part, *, search_seams=True):
    """Find a *preferred* verified circular winding, without changing fallback policy.

    A closed bead loop can be traversed from any seam and (for symmetric
    constant-width closed walls) in either direction.  Changing the traversal
    can avoid a large C-axis unwind from the previous layer.  Proposed starts
    still go through joint_circle's FK, limit and collision-checked arrival.

    If no winding is accessible, callers may retain the geometrically certified
    arc and run their normal deposition candidate search, *including the user's
    ordinary planar fallback policy*.  This function never filters candidates.
    """
    points=np.asarray(anchors, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 5:
        return points, arc, None
    if not np.allclose(points[0], points[-1], rtol=0., atol=1e-10):
        return points, arc, None
    count=len(points)-1
    center=transform_points(to_part, arc['center'])
    normal=np.asarray(to_part[:3, 2], dtype=float)
    if not search_seams:
        orbit=joint_circle(planner, center, normal,
                           transform_points(to_part, points[0]),
                           arc['direction'], arc['fit_error_mm'])
        return points, arc, orbit

    # Prefer where the previous deposition finished, then explore evenly
    # spaced seams. Never change source geometry or silently discard a wall.
    previous=np.asarray(planner.current_point, dtype=float)
    travel_distance=np.linalg.norm(transform_points(to_part, points[:-1])-previous, axis=1)
    nearest=int(np.argmin(travel_distance))
    indices=list(dict.fromkeys((nearest, 0, count//4, count//2, 3*count//4)))
    indices.sort(key=lambda i:(travel_distance[i],i))
    best=None
    # Reversing a closed, constant-flow contour deposits the identical swept
    # geometry while making the opposite rotary winding available.  This is
    # not permitted for paths with explicit direction-dependent extrusion;
    # the caller only invokes us on identity-mapped, unmodified solid rings.
    for reverse in (False, True):
        oriented=points[::-1] if reverse else points
        oriented_arc=({**arc,'direction':-arc['direction'],
                       'reverse_winding_for_entry':True} if reverse else arc)
        for original_index in indices:
            # Convert the preferred seam's source index after reversal.
            seam=(count-original_index)%count if reverse else original_index
            trial=np.concatenate((oriented[seam:count],oriented[:seam+1]))
            try:
                planner.audit.checkpoint()
                orbit=joint_circle(planner,center,normal,
                                   transform_points(to_part,trial[0]),
                                   oriented_arc['direction'],arc['fit_error_mm'])
            except PlanningError as exc:
                # If a checked candidate was found before the *shared*
                # speculative deadline expired, keep it. Other failures are
                # not optional and must retain their ordinary error semantics.
                if exc.code != 'SEGMENT_TIME_LIMIT' or best is None:
                    raise
                return best[1],best[2],best[3]
            if orbit is None:
                continue
            cost=float(planner.kinematics.time_score(planner.q,orbit.start))
            if best is None or cost < best[0]:
                best=(cost,trial,oriented_arc,orbit)
            # An already checked near-zero transition need not spend any
            # further CPU exploring equivalent winding seams.
            if cost < 2.0:
                return trial,oriented_arc,orbit
    return (points,arc,None) if best is None else (best[1],best[2],best[3])
