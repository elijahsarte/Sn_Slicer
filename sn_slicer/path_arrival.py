"""Direction/seam alternatives for unchanged source deposition geometry.

No kinematics or collision shortcuts: every proposal goes through the normal
path planner. The original ordering remains preferred when it is feasible.
"""
from dataclasses import replace
import numpy as np
from .audit import PATH_RETRY_FAILURES, PlanningError, advisory_path_motion
from .field import MappedPath
from .math3d import PATH_POSITION_EPSILON


def _closed_to_roundoff(points):
    if len(points) < 2:
        return False
    ends = points[[0, -1]]
    bound = 8*np.finfo(float).eps*np.maximum(1., np.abs(ends).max(axis=0))
    gap = ends[0]-ends[1]
    return np.isfinite(ends).all() and np.all(np.abs(gap) <= bound) and np.linalg.norm(gap) <= PATH_POSITION_EPSILON


def closed_wall_starts(path, mapped, *, source_vertices=None):
    """Yield existing source vertices as alternate starts of one closed wall."""
    if path.role not in ('wall', 'external') or path.arc is not None or len(path.points) < 4:
        return
    if not all(_closed_to_roundoff(points) for points in (path.points, mapped.points, mapped.source_points)):
        return
    arrays = [mapped.normals, mapped.volume_scales]
    if mapped.thickness_scales is not None:
        arrays.append(mapped.thickness_scales)
    if any(not np.array_equal(array[0], array[-1]) for array in arrays):
        return
    lengths = np.linalg.norm(np.diff(path.points, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    if cumulative[-1] <= 1e-8:
        return

    def rotate(array, start):
        return np.concatenate((array[start:-1], array[:start+1]))

    seen = {0}
    if source_vertices is None:
        source_vertices = (int(np.argmin(abs(cumulative[:-1]-cumulative[-1]*location)))
                           for location in (.5, .25, .75, .125, .875, .375, .625))
    for source in source_vertices:
        if not 0 <= source < len(lengths):
            continue
        if source in seen:
            continue
        seen.add(source)
        hits = np.flatnonzero(np.all(mapped.source_points[:-1] == path.points[source], axis=1))
        if len(hits) != 1:
            # An explicit layer-height boundary can have two distinct poses
            # at one source location; do not relocate the seam onto it.
            continue
        target = int(hits[0])
        if np.linalg.norm(mapped.points[target+1]-mapped.points[target]) < 1e-8:
            continue
        widths = (None if path.widths is None else
                  np.concatenate((path.widths[source:], path.widths[:source])))
        extrusion = (None if path.extrusion is None else
                     np.r_[0., path.extrusion[source+1:], path.extrusion[1:source+1]])
        new_path = replace(path, points=rotate(path.points, source), widths=widths, extrusion=extrusion)
        thickness = None if mapped.thickness_scales is None else rotate(mapped.thickness_scales, target)
        new_mapped = MappedPath(rotate(mapped.points, target), rotate(mapped.normals, target),
                                rotate(mapped.volume_scales, target), rotate(mapped.source_points, target), thickness)
        yield source, new_path, new_mapped


def reversed_open_path(path, mapped):
    """Reverse an undirected generated path, preserving every edge's attributes.

    External imported instructions, circular arcs and direction-annotated
    raster fronts have additional semantics and are deliberately left alone.
    Degenerate/height-transition edges also remain in their original order:
    their directional roundoff redistribution requires a separate proof.
    """
    if path.role not in ('wall', 'solid', 'infill') or path.arc is not None or path.front is not None:
        return None
    source = path.points
    n, m = len(source), len(mapped.points)
    if n < 2 or m < 2 or _closed_to_roundoff(source):
        return None
    if (mapped.source_points.shape != (m, 3) or mapped.normals.shape != (m, 3)
            or mapped.volume_scales.shape != (m,)
            or (mapped.thickness_scales is not None and mapped.thickness_scales.shape != (m,))
            or not np.array_equal(source[0], mapped.source_points[0])
            or not np.array_equal(source[-1], mapped.source_points[-1])):
        return None
    for points in (source, mapped.points, mapped.source_points):
        if (not np.isfinite(points).all() or
                np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= PATH_POSITION_EPSILON)):
            return None
    if path.widths is not None and path.widths.shape != (n-1,):
        return None
    if path.extrusion is not None and (path.extrusion.shape != (n,) or path.extrusion[0] != 0):
        return None
    # E[i] belongs to the edge ending at vertex i, not to that vertex itself.
    extrusion = None if path.extrusion is None else np.r_[0., path.extrusion[:0:-1]]
    widths = None if path.widths is None else path.widths[::-1].copy()
    thickness = None if mapped.thickness_scales is None else mapped.thickness_scales[::-1].copy()
    return (replace(path, points=source[::-1].copy(), widths=widths, extrusion=extrusion),
            replace(mapped, points=mapped.points[::-1].copy(), normals=mapped.normals[::-1].copy(),
                    source_points=mapped.source_points[::-1].copy(),
                    volume_scales=mapped.volume_scales[::-1].copy(), thickness_scales=thickness))


def plan_with_arrival_recovery(planner, chunk, path, mapped, material_area, path_index, *, resume_first=None):
    """Retry another exact start before any material from this path is emitted."""
    boundary = len(planner.plan.instructions)
    allow_edge_retry = getattr(planner.settings, 'instruction_shortcut_version', 0) >= 6
    initial_fallback = getattr(planner, '_contour_fallback', False)

    def untouched():
        return all(getattr(command, 'kind', 'extrude') != 'extrude'
                   for command in planner.plan.instructions[boundary:])

    try:
        with advisory_path_motion():
            if resume_first is not None:
                return resume_first()
            return planner._plan_path_impl(chunk, path, mapped, material_area, path_index)
    except PlanningError as original:
        arrival_failure = (resume_first is None and original.code in {'NO_ARRIVAL_ROUTE', 'BUILD_DIRECTION_UNREACHABLE'}
                           and len(planner.plan.instructions) == boundary)
        # An expired restored first segment may offer just one private
        # whole-wall alternative. Never restart that segment or extend
        # its enclosing deadline, and never retry after an extrusion.
        timed_out = (resume_first is not None and original.code == 'SEGMENT_TIME_LIMIT'
                     and path.role == 'wall' and mapped.thickness_scales is not None
                     and _closed_to_roundoff(path.points))
        # An untouched open wall can try its one certified opposite endpoint
        # after a bounded first-edge timeout, just as it already does after
        # NO_DEPOSITION_ROUTE.  This starts a different checked source edge;
        # it never restarts the timed-out segment or extends its deadline.
        open_wall_timeout = (original.code == 'SEGMENT_TIME_LIMIT'
                             and path.role == 'wall' and not _closed_to_roundoff(path.points))
        first_edge_failure = (allow_edge_retry and getattr(planner, '_verify_prefix', None) is None
                              and (timed_out or open_wall_timeout
                                   or original.code in {'NO_DEPOSITION_ROUTE', 'UNSUPPORTED_MOTION'})
                              and untouched())
        if not (arrival_failure or first_edge_failure):
            raise
        reverse = reversed_open_path(path, mapped)
        if reverse is not None:
            # There is just one alternative direction, so it gets the normal
            # configured arrival budget rather than a fraction meant for seams.
            alternatives = [(len(path.points)-1, *reverse, 'reverse', planner.settings.arrival_time_limit)]
        else:
            allowance = min(12., planner.settings.arrival_time_limit/3)
            alternatives = ((position, rotated, values, 'seam', allowance)
                            for position, rotated, values in closed_wall_starts(path, mapped))
        offered_wall_proof = False
        for position, proposal, values, kind, allowance in alternatives:
            planner.audit.checkpoint()
            if first_edge_failure:
                planner._contour_fallback = initial_fallback
            stage = 'arrival_reverse' if kind == 'reverse' else 'arrival_seam'
            planner.audit.emit(stage+'_candidate',
                               'Trying the other endpoint of the same open path' if kind == 'reverse'
                               else 'Trying another start on the same closed wall',
                               level='DEBUG', data={'source_vertex':position, 'seconds':allowance,
                                                    'trigger': original.code})
            # A new start can clear the first edge but encounter a later
            # short return. Try one whole wall before committing that prefix.
            if (first_edge_failure and kind == 'seam' and not offered_wall_proof
                    and proposal.role == 'wall' and values.thickness_scales is not None):
                from .sharp_return_wall import try_sharp_return_seams
                offered_wall_proof = True
                if try_sharp_return_seams(planner, chunk, proposal, values, material_area,
                                          path_index, alternate=(position, allowance)):
                    planner.audit.emit('arrival_seam_recovered', 'Validated the alternate wall in a private trial',
                                       data={'source_vertex':position, 'original_geometry_retained':True})
                    return True
            if timed_out:
                raise original
            try:
                with advisory_path_motion():
                    result = planner._plan_path_impl(chunk, proposal, values, material_area, path_index,
                                                     arrival_limit=allowance)
            except PlanningError as error:
                if first_edge_failure:
                    if error.code not in PATH_RETRY_FAILURES or not untouched():
                        raise
                elif (len(planner.plan.instructions) != boundary or error.code not in
                      {'NO_ARRIVAL_ROUTE', 'BUILD_DIRECTION_UNREACHABLE', 'SEGMENT_TIME_LIMIT'}):
                    raise
            else:
                if result is False:
                    # A failed meaningful arrival cannot be recovered by
                    # silently treating its source as a zero-length path.
                    raise original
                planner.audit.emit(stage+'_recovered', 'Validated the path from an alternate start',
                                   data={'source_vertex':position, 'original_geometry_retained':True})
                return result
        raise


def held_arrival_candidate(kin, point, normal, current, settings):
    """Non-extruding approach using the previously accepted relative posture.

    The requested deposition normal remains the quality reference. The
    returned endpoint is only a proposal: callers must check the endpoint,
    full travel route, and subsequent deposition independently.
    """
    from .math3d import angle
    prior = kin.forward(current)
    rotation = prior.frames[kin.machine.bed][:3, :3]
    actual = rotation.T @ prior.up
    heading = rotation.T @ prior.frames[kin.machine.tool][:3, :3] @ kin.tool_tangent
    candidate = kin.generic_ik.affine_continuation(point, actual, heading, current, settings)
    if candidate is None:
        return None
    bed = candidate.pose.frames[kin.machine.bed][:3, :3]
    deviation = angle(candidate.pose.up, bed @ normal)
    return replace(candidate, orientation_error=deviation,
                   degraded=deviation > settings.orientation_tolerance)


def upright_clearance_arrivals(planner, point, normal, tangent, rotary):
    """Propose upright alternatives while retaining the source normal error."""
    from .coherent_wall import profiled_directions
    from .math3d import angle
    from .quality import candidate_quality

    kin = planner.kinematics
    seen = set()
    for direction, heading in profiled_directions(planner, point, normal, tangent):
        planner.audit.checkpoint()
        candidates = []
        for candidate in kin.generic_ik.upright_arrival_candidates(
                point, direction, heading, planner.q, planner.settings, planner.audit, rotary=rotary):
            key = candidate.pose.q.tobytes()
            if key in seen:
                continue
            seen.add(key)
            bed = candidate.pose.frames[kin.machine.bed][:3, :3]
            error = angle(candidate.pose.up, bed @ normal)
            candidates.append(replace(candidate, orientation_error=error,
                                      degraded=error > planner.settings.orientation_tolerance))
        yield from sorted(candidates, key=candidate_quality)
