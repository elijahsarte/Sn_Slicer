"""Part-space deposition routes for a straight raster advancing from a rim.

Original geometry. The route parameters are independent of machine axes. IK
supplies the joint coordinates and the collision world tests actual attachments.
"""
from collections import Counter
from dataclasses import dataclass, replace
from itertools import chain, zip_longest

import numpy as np

from .audit import PlanningError
from .field import MappedPath
from .instruction_shortcuts import ProofAudit
from .math3d import angle, transform_points, unit


# Compatibility export for callers of the existing seam helper.
from .path_arrival import closed_wall_starts


@dataclass
class TargetRouteSpace:
    """The continuous orientation and heading fiber over one part-space TCP."""
    point: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    side: np.ndarray

    @classmethod
    def at(cls, point, normal, tangent):
        up = unit(normal)
        forward = tangent-up*np.dot(tangent, up)
        if np.linalg.norm(forward) < 1e-10:
            forward = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])
        forward = unit(forward)
        return cls(np.asarray(point), up, forward, np.cross(up, forward))

    def frame(self, tilt, azimuth, roll=0.):
        radial = np.cos(azimuth)*self.forward + np.sin(azimuth)*self.side
        normal = np.cos(tilt)*self.up + np.sin(tilt)*radial
        meridian = np.cos(tilt)*radial - np.sin(tilt)*self.up
        heading = np.cos(roll)*meridian + np.sin(roll)*np.cross(normal, meridian)
        return normal, heading

    def near_samples(self, spacing):
        radii = sorted({min(np.pi/2, multiple*spacing) for multiple in (1, 2, 4)})
        return [(radius, azimuth) for radius in radii for azimuth in np.arange(4)*np.pi/2]

    def samples(self, count, *, near_spacing=None):
        # Retain the transverse side faces and whole Fibonacci sphere. The
        # deposition search adds small off-normal tilts before large angles.
        samples = [(np.pi/2, azimuth) for azimuth in (np.pi/2, -np.pi/2)]
        samples.extend((np.arccos(1-2*(i+.5)/count), np.pi*(3-np.sqrt(5))*i)
                       for i in range(count))
        if near_spacing is not None:
            samples.extend(self.near_samples(near_spacing))
            samples.sort(key=lambda sample: sample[0])
        for tilt, azimuth in samples:
            yield self.frame(tilt, azimuth)


def target_candidates(planner, point, normal, tangent, rotary, *, deposition, nearby=False):
    """Lazy contact-guided IK for arbitrary machines, alongside nominal IK."""
    from .quality import deposition_height
    settings, kin, audit = planner.settings, planner.kinematics, planner.audit
    space = TargetRouteSpace.at(point, normal, tangent)
    spacing = np.deg2rad(settings.orientation_tolerance)
    directions = (space.samples(settings.route_samples, near_spacing=spacing if deposition else None)
                  if not nearby else (space.frame(*sample) for sample in space.near_samples(spacing)))
    frames = ((direction, heading, rotary) for direction, heading in directions)
    # Free tool roll matters to non-axisymmetric arms and independent
    # attachments even when the TCP and deposited bead normal coincide.
    rolls = () if rotary or nearby else ((*space.frame(0., 0., np.pi*(3-np.sqrt(5))*i), True)
                                        for i in range(settings.route_samples))
    witnesses = ()
    if deposition:
        witnesses = ((direction, space.forward, rotary) for direction in
                     planner.deposition_support.iter_normal_proposals(point, space.up, planner._layer_thickness,
                                                                     audit=audit))
    from .search_frontier import certified_direction_stream
    from .normal_clearance import rigid_tool_normal_obstruction, axial_material_obstruction
    stats=getattr(getattr(planner,'plan',None),'stats',None)
    prune=(getattr(planner,'_verify_prefix',None) is None and not getattr(kin,'wrist_sequence',None) and not getattr(kin,'analytic_cartesian',False))
    if prune:
        frames=certified_direction_stream(frames,kin,planner.world,point,settings.orientation_tolerance,audit,stats)
        rolls=certified_direction_stream(rolls,kin,planner.world,point,settings.orientation_tolerance,audit,stats)
    seen = set()
    for pair in zip_longest(rolls, witnesses, frames):
        for stream_index,frame in enumerate(pair):
            if frame is None:
                continue
            audit.checkpoint()
            target, heading, set_heading = frame
            key = tuple(np.round(np.r_[target, heading] if set_heading else target, 10))
            if key in seen:
                continue
            seen.add(key)
            if rotary:
                heading = np.asarray(tangent)-target*np.dot(tangent, target)
                if np.linalg.norm(heading) < 1e-9:
                    continue
                heading = unit(heading)
            if (stream_index==1 and prune
                    and rigid_tool_normal_obstruction(kin,planner.world,point,target,settings.orientation_tolerance)):
                if stats is not None:stats['certified_direction_proposals_skipped']=stats.get('certified_direction_proposals_skipped',0)+1
                continue
            if deposition:
                height = deposition_height(planner._layer_thickness, angle(target, normal))
                if not planner.deposition_support.contacts(np.array([point]), np.array([target]), height)[0]:
                    continue
            if (deposition and prune and axial_material_obstruction(kin,planner.world,point,target,settings.orientation_tolerance)):
                if stats is not None:stats['material_ik_families_skipped']=stats.get('material_ik_families_skipped',0)+1
                continue
            choices = kin.solve(point, target, heading, planner.q, settings, audit, rotary=set_heading)
            for choice in choices:
                pose = choice.pose
                bed = pose.frames[planner.machine.bed][:3,:3]
                error = angle(pose.up, bed@normal)
                if not planner.world.check_pose(pose, point).clear:
                    continue
                if rotary and angle(pose.frames[planner.machine.tool][:3,:3]@kin.tool_tangent,
                                    bed@heading) > settings.orientation_tolerance:
                    continue
                yield [replace(choice, orientation_error=error, degraded=error>settings.orientation_tolerance)], 'quality_fallback'


@dataclass
class BeadRouteSpace:
    centers: np.ndarray
    up: np.ndarray
    advance: np.ndarray
    height: float
    width: float

    def section(self, tilt):
        """Normal, height and width at any signed transverse tilt in radians."""
        c, s = np.cos(tilt), np.sin(tilt)
        normal = c*self.up + s*self.advance
        height = float(np.hypot(self.height*c, self.width*s))
        return normal, height, self.width*self.height/height

    def point(self, u, tilt):
        """TCP at continuous path fraction u, referenced to the bead centre."""
        normal, height, _ = self.section(tilt)
        return self.centers[0] + np.asarray(u)[..., None]*(self.centers[1]-self.centers[0]) + normal*height/2

    def envelope_error(self, tilt):
        # Hausdorff distance between the two rectangular transverse sections.
        normal, height, width = self.section(tilt)
        c, s = np.dot(normal, self.up), np.dot(normal, self.advance)
        rotation = np.array([[c, -s], [s, c]])
        signs = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
        original = .5*np.array([self.height, self.width])
        tilted = .5*np.array([height, width])
        def outside(points, half):
            return np.linalg.norm(np.maximum(np.abs(points)-half, 0.), axis=1).max()
        return max(outside((signs*tilted)@rotation.T, original),
                   outside((signs*original)@rotation, tilted))

    def tilts(self, resolution):
        # Start at the exact side face, then bisect the interval on either side
        # of the original normal. No table of machine positions or joint names.
        yield np.pi/2
        yield -np.pi/2
        intervals = 2
        while 180/intervals >= resolution:
            for numerator in range(intervals-1, 0, -2):
                angle = (np.pi/2)*numerator/intervals
                yield angle
                yield -angle
            intervals *= 2


@dataclass
class CheckedRasterRoute:
    path: object
    mapped: MappedPath
    start: object
    end: object
    arrival: list


def _raster_endpoints_possible(support, points, direction, height, role):
    """Necessary contact test for a two-point, constant-section proposal.

    A straight bridge can only cover an interior gap. Reproduce the two
    endpoint samples of MaterialSupport.check_path, including interpolation
    roundoff at t=1 and the extra normalization before contacts().
    """
    if support.substrates:
        return True
    a, b = points
    t = np.array([[0.], [1.]])
    samples = a + t*(b-a)
    normals = unit(direction + t*(direction-direction))
    direct = support.contacts(samples, normals, height)
    if direct.all():
        return True
    if role not in ('infill', 'solid', 'external') or support.settings.max_bridge_span <= 0:
        return False
    return bool((direct | support.contacts(samples, normals, height, anchors=True)).all())


def find_raster_route(planner, chunk, path, mapped):
    """Test a whole deposition line and its approach before changing the job."""
    if (path.front is None or path.extrusion is not None
            or mapped.thickness_scales is not None or not np.array_equal(path.points, mapped.points)
            or not np.array_equal(path.points, mapped.source_points)
            or not np.all(mapped.volume_scales == 1) or not np.all(mapped.normals == [0, 0, 1])):
        return None
    line = path.points[[0, -1]]
    axis = line[1]-line[0]
    length = np.linalg.norm(axis)
    if length <= 1e-8:
        return None
    tangent = axis/length
    distance = (path.points-line[0])@tangent
    if (np.any(np.diff(distance) < 0) or
            np.max(np.linalg.norm(path.points-line[0]-distance[:, None]*tangent, axis=1)) > 1e-9):
        return None
    settings, kin, audit = planner.settings, planner.kinematics, planner.audit
    source_width = settings.line_width
    if path.widths is not None:
        if (path.widths.shape != (len(path.points)-1,) or not len(path.widths)
                or not np.all(path.widths == path.widths[0])
                or not 0. < path.widths[0] <= settings.line_width):
            return None
        source_width = float(path.widths[0])
    up = np.array([0., 0., 1.])
    height = path.thickness if path.thickness is not None else settings.layer_height
    space = BeadRouteSpace(line-up*height/2, up, unit(np.r_[path.front, 0.]), height, source_width)
    rotation = chunk.to_part[:3,:3]
    tangent = rotation@tangent
    rejections = Counter()
    warm = []
    if planner.plan.instructions:
        previous = planner.plan.instructions[-1]
        if previous.kind == "extrude" and previous.chunk == chunk.id and previous.layer == path.layer:
            prior = rotation.T@previous.normal
            tilt = float(np.arctan2(prior@space.advance, prior@space.up))
            if np.deg2rad(settings.orientation_tolerance) < abs(tilt) <= np.pi/2:
                warm.append(tilt)
    try:
        with audit.deadline(settings.arrival_time_limit, operation="lateral_raster_search"):
            for tilt in chain(warm, space.tilts(settings.orientation_tolerance)):
                audit.checkpoint()
                normal, bead_height, width = space.section(tilt)
                shape_error = space.envelope_error(tilt)
                tolerance = settings.chord_tolerance + settings.position_tolerance
                if shape_error > tolerance:
                    rejections['section_envelope'] += 1
                    continue
                local = space.point([0., 1.], tilt)
                points = transform_points(chunk.to_part, local)
                direction = rotation@normal
                # Only prefilter speculative rows. The mandatory executed
                # path and all surviving proposals still use every sample.
                if not _raster_endpoints_possible(planner.deposition_support, points, direction,
                                                  bead_height, path.role):
                    rejections['material_support'] += 1
                    continue
                try:
                    planner.deposition_support.check_path(points, [direction]*2, bead_height, path.role,
                                                         ProofAudit(audit))
                except PlanningError as exc:
                    if exc.code != 'UNSUPPORTED_DEPOSITION':
                        raise
                    rejections['material_support'] += 1
                    continue
                from .normal_clearance import bed_arm_normal_obstruction
                if bed_arm_normal_obstruction(kin, planner.world, points[0], direction, settings.orientation_tolerance):
                    rejections['bed_clearance'] += 1
                    continue
                def starts():
                    held = kin.generic_ik.affine_continuation(points[0], direction, tangent, planner.q, settings)
                    if held is not None:
                        yield held
                    upright = kin.generic_ik.rotary_orientation_continuation(
                        points[0], direction, tangent, planner.q, settings, rotary=False, upright=True)
                    if upright is not None:
                        yield upright
                    options = kin.solve(points[0], direction, tangent, planner.q, settings, audit, broad=True)
                    if not options:
                        rejections['start_ik'] += 1
                    yield from options

                for start in starts():
                    if not planner.world.check_pose(start.pose, points[0]).clear:
                        rejections['start_collision'] += 1
                        continue
                    ends = kin.solve(points[1], direction, tangent, start.pose.q, settings, audit)
                    for end in ends:
                        if not planner.world.check_pose(end.pose, points[1]).clear:
                            rejections['end_collision'] += 1
                            continue
                        trace, normals = planner._motion_trace(end.pose.q, points[1], start.pose.q, points[0])
                        expected = np.linspace(*points, len(trace))
                        offsets = np.linalg.norm(trace-expected, axis=1)
                        arc = np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()
                        angular_error = np.arccos(np.clip(normals@direction, -1., 1.))
                        # The firmware trace is the TCP on the bead's top face.
                        # Its farthest transverse corner lies a full height below it.
                        radius = np.hypot(bead_height, width/2)
                        if (arc > 1.05*length or np.max(np.rad2deg(angular_error)) > settings.orientation_tolerance+1e-6
                                or np.max(offsets+2*radius*np.sin(angular_error/2)) + shape_error > tolerance+1e-9):
                            rejections['motion_fidelity'] += 1
                            continue
                        try:
                            planner.deposition_support.check_path(trace, normals, bead_height, path.role, ProofAudit(audit))
                        except PlanningError as exc:
                            if exc.code != 'UNSUPPORTED_DEPOSITION':
                                raise
                            rejections['motion_support'] += 1
                            continue
                        if not planner.world.sweep(start.pose.q, end.pose.q, points).clear:
                            rejections['deposition_collision'] += 1
                            continue
                        arrival = planner._travel_routes(start.pose.q, points[0], direction)
                        if arrival is None:
                            rejections['arrival_route'] += 1
                            continue
                        source_widths = np.array([source_width]) if path.widths is not None else None
                        new_path = replace(path, points=line, thickness=bead_height, front=None, widths=source_widths)
                        new_map = MappedPath(local, np.tile(normal,(2,1)), np.full(2, height/bead_height), line)
                        audit.emit('lateral_raster', 'Checked a rim-supported deposition route',
                                   data={'layer': path.layer, 'tilt_degrees': float(np.rad2deg(tilt)),
                                         'part_normal': direction, 'bead_height_mm': bead_height,
                                         'bead_width_mm': width, 'section_error_mm': shape_error,
                                         'rejections': dict(rejections)})
                        return CheckedRasterRoute(new_path, new_map, start, end, arrival)
    except PlanningError as exc:
        if exc.code != 'SEGMENT_TIME_LIMIT':
            raise
        rejections['search_time_limit'] += 1
        audit.checkpoint()
    audit.emit('lateral_raster_search', 'Lateral raster search exhausted. Trying the prepared path.',
               data={'layer': path.layer, 'rejections': dict(rejections)})
    return None
