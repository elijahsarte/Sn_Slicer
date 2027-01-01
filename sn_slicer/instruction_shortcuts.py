"""Instruction cycles with a bounded geometric and material certificate.

One two-layer cycle is checked against the preceding cycle and its own
deposition history. Older cycles and the fixed prefix are excluded by a
plane normal to the chunk's build axis. Output copies reuse that certificate.
"""

from .performance import timed
from collections import deque
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, dataclass, replace

import numpy as np

from .audit import PlanningError
from .collision import CollisionWorld
from .math3d import transform_points, unit
from .support import MaterialSupport


class PathCursor:
    def __init__(self, paths):
        self.source = iter(paths)
        self.index = 0
        self.pending = deque()

    def __iter__(self):
        return self

    def __next__(self):
        if self.pending:
            return self.pending.popleft()
        path = next(self.source)
        index, self.index = self.index, self.index+1
        return index, path

    def restore(self, paths):
        self.pending.extendleft(reversed(paths))

    @property
    def can_skip(self):
        return not self.pending and getattr(self.source, 'can_skip', False)

    def skip_layers(self, block):
        self.source.skip_layers(block['last_layer'], block['path_count'], block['previous'])
        self.index += block['path_count']-1


class ProofAudit:
    """Keep speculative certificate geometry out of the printer's replay."""
    def __init__(self, audit):
        self.audit = audit

    def checkpoint(self):
        self.audit.checkpoint()

    @contextmanager
    def scope(self, *args, **kwargs):
        yield

    @contextmanager
    def transaction(self):
        yield

    def emit(self, *args, **kwargs):
        pass

    def record_material(self, *args):
        pass

    def record_segment_geometry(self, *args, **kwargs):
        # TrialAudit replays its buffered geometry records on commit to any
        # owner audit. A proof wrapper must absorb them like record_material:
        # speculative certificate geometry never enters the printer replay.
        pass

    def record_solver_evaluation(self, *args, **kwargs):
        pass

    def record_solver_result(self, *args, **kwargs):
        pass

    def set_state(self,*args):
        pass

    def optional_search_deadline(self,seconds=2.):
        return self.audit.optional_search_deadline(seconds)

    def rotary_search_deadline(self):
        return self.audit.rotary_search_deadline()

    def split_deadline(self, fraction=.5, *, reserve=0.):
        return self.audit.split_deadline(fraction, reserve=reserve)

    def deadline(self,*args,**kwargs):
        return self.audit.deadline(*args,**kwargs)

    # Read-only configuration, worker handles and deadline state come from the
    # wrapped audit. Private trials use this wrapper as their owner audit and
    # read these attributes for rejection diagnostics and deadline bounding;
    # writes remain suppressed by the methods above.
    @property
    def settings(self):
        return self.audit.settings

    @property
    def pause(self):
        return self.audit.pause

    @property
    def cancel(self):
        return self.audit.cancel

    @property
    def performance(self):
        return self.audit.performance

    @property
    def run_id(self):
        return self.audit.run_id

    @property
    def _deadline(self):
        return self.audit._deadline

    @_deadline.setter
    def _deadline(self, value):
        self.audit._deadline = value

    def remaining_deadline(self):
        return self.audit.remaining_deadline()


@dataclass
class CopyResult:
    paths: list
    beads: list
    path_block: dict | None = None


@dataclass
class CycleCertificate:
    """A physically certified repeating cycle, including its source closure.

    The first two layers have already been printed, whereas later copies may
    need different *non-extruding* routes after previous material exists.  In
    particular, never infer the first-cycle closure offset from the number of
    instructions in a repaired copy: inserted travel legs change that offset.
    """
    commands: list
    traces: dict
    shapes: dict
    closure: list
    repaired_transitions: int = 0


def terminal_cycle_prefix(commands, first_layer):
    """The first parity of a proven two-layer cycle (no second-layer closure)."""
    end = next((i for i,c in enumerate(commands) if c.layer != first_layer), len(commands))
    if (end == 0 or end == len(commands) or not any(c.kind == 'extrude' for c in commands[:end])
            or any(c.layer == first_layer for c in commands[end:])):
        raise ValueError('Cannot identify the complete first parity of the instruction cycle')
    return end


def append_terminal_copy(p, commands, traces, shapes, copy_index, height, axis, joint_axis,
                         *, affine=False):
    """Publish ONLY a prefix of a previously certified additional full cycle.

    The cycle proof has covered all poses/support/limits of this translation;
    the unneeded second parity and closure are never emitted or registered.
    """
    from .instruction_blocks import recipe, records
    from .planner import Instruction
    start = len(p.plan.instructions)
    block = recipe(commands, 1, height, copy_index, 2, timing_guard=True,
                   point_axis=axis, joint_axis=joint_axis)
    expanded = [Instruction(**r) for r in records(block)]
    p.plan.instructions.extend(expanded)
    shift = copy_index*height*axis
    beads = []
    for i, (points,normals) in traces.items():
        if i >= len(commands):
            continue
        p.audit.checkpoint()
        h,w = shapes[i]
        p._deposit_trace(points+shift, normals, h, w, affine=affine)
        beads.append([start+i,h,w])
    for command in expanded:
        if command.kind in ('retract','unretract'):
            p._retracted = command.kind == 'retract'
    final=expanded[-1]
    p.q,p.current_point=np.asarray(final.joints),np.asarray(final.point)
    p._context.update(layer=final.layer,role=final.role)
    p._target_start_normal=np.asarray(final.normal).copy()
    p._bulk_cycles.append((start,len(p.plan.instructions),block))
    p.plan.stats['shortcut_instructions']=p.plan.stats.get('shortcut_instructions',0)+len(expanded)
    p.plan.stats['shortcut_layers']=p.plan.stats.get('shortcut_layers',0)+1
    p.audit.set_state('planner',{'joints':p.q,'point':p.current_point,'context':p._context,
                                 'retracted':p._retracted,'field_active':False,
                                 'contour_fallback':False,'instruction_count':len(p.plan.instructions)})
    p.audit.emit('instruction_cycle','Copied the certified terminal parity without a second layer',
                 data={'start_index':start,'count':len(expanded),'block':block},
                 visual={'instruction':asdict(final)})
    return beads


def _path_equal(source, target, dz, tolerance):
    a, ma = source
    b, mb = target
    if a.role != b.role or a.thickness != b.thickness or a.arc is not None or b.arc is not None:
        return False
    for x, y in ((a.extrusion, b.extrusion), (a.widths, b.widths)):
        if (x is None) != (y is None) or (x is not None and not np.array_equal(x, y)):
            return False
    for x, y in ((a.points, b.points), (ma.points, mb.points), (ma.source_points, mb.source_points)):
        if x.shape != y.shape or not np.allclose(x+[0., 0., dz], y, atol=tolerance, rtol=0):
            return False
    return (np.array_equal(ma.normals, mb.normals)
            and np.array_equal(ma.volume_scales, mb.volume_scales))


def _trace(planner, q0, q1, start_point, end_point):
    kin, settings = planner.kinematics, planner.settings
    resolution = np.where(kin.rotary, min(2., settings.collision_step_deg), planner.support.spacing)
    count = max(5, int(np.ceil(np.max(np.abs(q1-q0)/resolution)))+1,
                int(np.ceil(np.linalg.norm(np.asarray(end_point)-start_point)/planner.support.spacing))+1)
    if count > 4096:
        raise ValueError("Template motion exceeds the existing motion sample limit")
    points, normals = [], []
    fractions = np.linspace(0., 1., count)
    for start in range(0, count, 64):
        p, n = kin.part_poses(q0+(q1-q0)*fractions[start:start+64, None])
        points.extend(p)
        normals.extend(n)
    return np.asarray(points), np.asarray(normals)


from .translation_symmetry import certified_xyz_carriage_equivariance


class InstructionShortcuts:
    def __init__(self, planner, chunk):
        self.planner, self.chunk = planner, chunk
        self.region = None
        self.attempted = set()
        self.affine_attempted = set()
        self.speculative_attempted = set()
        # When a reusable template cannot pass the material certificate,
        # continue printing the excluded prefix normally and retry a fresh
        # two-layer template at a later, still-uncommitted layer boundary.
        # This is PRIVATE to the current instruction planner; modifying the
        # chunk's reference regions would invalidate replay/resume hashes.
        self.retry_regions = {}
        self._material_retry_counts = {}
        self.sources = []
        self.shapes = {}
        self.axis = unit(chunk.to_part[:3,2])
        self.joint_axis = np.zeros(len(planner.q))

    def eligible(self):
        p = self.planner
        return (p.settings.fast_slicing and not getattr(p.settings,'strict_cone_tip_clearance',False)
                and p.settings.instruction_shortcut_version >= 2
                and not getattr(p,'_schedule_interleaved',False)
                and p.settings.backend == "builtin" and not p.plan.preview
                and p._verify_prefix is None
                and (p.kinematics.analytic_cartesian or p.kinematics.wrist_sequence
                     or certified_xyz_carriage_equivariance(p.kinematics))
                and self.chunk.classification is not None and not self.chunk.classification["field"]
                and np.allclose(self.chunk.to_part[:3,:3].T@self.chunk.to_part[:3,:3],np.eye(3),atol=1e-10,rtol=0)
                and not p.world.assumed_solids and not p.support.substrates
                and not p.settings.intent_regions)

    @staticmethod
    def _material_rejection(reason):
        """Only a material-related certificate failure merits trimming a prefix.

        A joint-limit or non-equivariant-geometry failure cannot be cured by
        pretending the already-printed bottom layers were never present.
        """
        return any(marker in str(reason).lower() for marker in (
            "template move collides", "older material can reach",
            "fixed printed prefix can reach", "older material can reach a repeated",
        ))

    def retry_after_material_collision(self, region, reason, *, next_layer):
        """Offer a later, *unprinted* two-layer template without erasing output.

        Moving upward by two layers preserves the established parity and the
        exact section/flow pattern. The first failed template is not copied;
        ordinary machine planning writes those layers. Reattempts are bounded
        so identical repeating self-collisions cannot trigger unbounded work.
        """
        if not self._material_rejection(reason):
            return False
        source_record = getattr(region, 'source_record', region.record())
        origin = int(source_record['first_layer'])
        attempts = self._material_retry_counts.get(origin, 0)
        start = max(int(next_layer), region.first_layer+2)
        if (attempts >= 3 or start+3 > region.last_layer
                or start in self.retry_regions):
            return False
        narrowed = replace(region, first_layer=start)
        narrowed.source_record = source_record
        self.retry_regions[start] = narrowed
        self._material_retry_counts[origin] = attempts+1
        self.planner.audit.emit(
            'shortcut_prefix_excluded',
            'Retaining completed lower layers and retrying a shorter instruction shortcut',
            data={'chunk': self.chunk.id, 'original_region': source_record,
                  'excluded_layer_range': [region.first_layer, start-1],
                  'next_template_layers': [start, start+1],
                  'remaining_last_layer': region.last_layer,
                  'reason': str(reason), 'retry_number': attempts+1})
        return True

    def observe(self, index, path, mapped):
        if not self.eligible():
            return
        if self.region is None:
            region = self.retry_regions.pop(path.layer, None)
            if region is None:
                region = next((r for r in self.chunk.homogeneity
                               if r.first_layer == path.layer and r.first_layer not in self.attempted), None)
            if region is None:
                return
            self.region = region
            p = self.planner
            self.start = len(p.plan.instructions)
            self.q0, self.point0 = p.q.copy(), p.current_point.copy()
            self.joint_axis[:3] = p.kinematics.forward(self.q0).frames[p.machine.bed][:3,:3]@self.axis
            self.retracted = p._retracted
            self.prefix_top = (-np.inf if p.world.material_bounds is None else
                               self._project_bounds(p.world.material_bounds)[1])
            self.material_start = len(p.world.centers)
            self.support_start = len(p.support.beads)
            self.sources, self.shapes = [], {}
        if path.layer < self.region.first_layer+2:
            self.sources.append((index, (path, mapped), len(self.planner.plan.instructions)))

    def observed_beads(self, printable):
        if self.region is not None:
            if not printable:
                self.attempted.add(self.region.first_layer)
                self.region = None
                return
            self.shapes.update({i: (height, width) for i, height, width in self.planner._path_beads})

    @timed('shortcut.instruction_copy')
    def try_copy(self, current, cursor):
        if self.region is None:
            # For a tangent-following contour the fixed-upright affine
            # constructor cannot preserve the requested rotary quality. Use
            # the exact ordinary machine planner on a private two-parity
            # source instead, then certify bulk reuse. Straight contours
            # retain the faster analytic affine proof.
            from .contours import classify_contour
            path = current[1][0]
            curved = (path.arc is not None or self.planner.settings.intent=='curved'
                      or (path.role=='wall' and classify_contour(
                          path.points,self.planner.settings.intent,
                          self.planner.settings.chord_tolerance,
                          self.planner.settings.smoothing,
                          self.planner.settings.smoothing_length).curved))
            if curved and not (self.planner.settings.instruction_shortcut_version >= 7
                               and self.planner.settings.intent == 'auto' and path.arc is None
                               and self.planner.settings.allow_planar_fallback):
                from .speculative_cycle import try_speculative
                result=try_speculative(self,current,cursor)
                if result is not None:return result
            else:
                from .affine_shortcut import try_block
                result=try_block(self,current,cursor)
                if result is not None:return result
        if self.region is None or current[1][0].layer < self.region.first_layer+2:
            return None
        region = self.region
        self.attempted.add(region.first_layer)
        self.region = None
        p = self.planner
        if not self.sources or not self.eligible():
            return None
        count = (region.last_layer-region.first_layer+1)//2-1
        if count < 1:
            return None
        last_layer = region.first_layer+2*(count+1)-1
        if p.settings.instruction_shortcut_version >= 3 and cursor.can_skip:
            if current[1][0].layer != region.first_layer+2:
                return None
            try:
                with p.audit.deadline(p.settings.arrival_time_limit, operation='instruction_shortcut_certificate'):
                    tail = 0
                    height = 2*p.settings.layer_height
                    if (p.settings.instruction_shortcut_version >= 7 and last_layer < region.last_layer):
                        try:
                            certificate = self._certify_cycle(count+1, height, region)
                            tail = terminal_cycle_prefix(certificate.commands, region.first_layer)
                        except (ValueError, PlanningError) as exc:
                            if isinstance(exc, PlanningError) and exc.code in ('CANCELLED','LOG_STORAGE','DISPLAY_STORAGE'):
                                raise
                            tail = 0
                    if not tail:
                        certificate = self._certify_cycle(count, height, region)
            except (ValueError, PlanningError) as exc:
                if isinstance(exc, PlanningError) and exc.code in ('CANCELLED', 'LOG_STORAGE', 'DISPLAY_STORAGE'):
                    raise
                self.retry_after_material_collision(region, str(exc), next_layer=current[1][0].layer)
                p.audit.emit('shortcut_declined', 'Homogeneous geometry needs ordinary instruction planning',
                             data={'chunk': self.chunk.id, 'region': region.record(), 'reason': str(exc)})
                return None
            height = 2*p.settings.layer_height
            path_block = {'chunk': self.chunk.id, 'first_contour': current[0],
                          'last_contour': current[0]+count*len(self.sources)-1,
                          'first_layer': region.first_layer+2, 'last_layer': last_layer,
                          'path_count': count*len(self.sources),
                          'region': getattr(region, 'source_record', region.record()),
                          'previous': (self.sources[-1][1][0].points[-1]+[0., 0., count*height]).tolist(),
                          'last_role': self.sources[-1][1][0].role}
            # The canonical section/parity generator has no layer-dependent
            # inputs inside this certified interval. Skip it directly rather
            # than constructing and comparing all its repeated target paths.
            if tail:
                first_sources = [source for source in self.sources if source[1][0].layer == region.first_layer]
                if not first_sources:
                    raise ValueError('Terminal parity has no source paths')
                final_path = first_sources[-1][1][0]
                path_block.update(last_layer=last_layer+1,
                                  path_count=path_block['path_count']+len(first_sources),
                                  last_contour=path_block['last_contour']+len(first_sources),
                                  previous=(final_path.points[-1]+[0.,0.,(count+1)*height]).tolist(),
                                  last_role=final_path.role)
            result = (self._copy_bulk(count, height, certificate, path_block, tail=tail) if tail
                      else self._copy_bulk(count, height, certificate, path_block))
            cursor.skip_layers(path_block)
            return result
        consumed = [current]
        while consumed[-1][1][0].layer <= last_layer:
            try:
                consumed.append(next(cursor))
            except StopIteration:
                break
        if consumed[-1][1][0].layer > last_layer:
            cursor.restore([consumed.pop()])
        height = 2*p.settings.layer_height
        source_count = len(self.sources)
        reason = None
        if len(consumed) != count*source_count:
            reason = "Repeated layers have a different number of paths"
        elif sum(len(path.points) for _, (path, _) in consumed) > 1_000_000:
            reason = "Instruction shortcut exceeds its prepared-point budget"
        else:
            for j, (_, target) in enumerate(consumed):
                p.audit.checkpoint()
                _, source, _ = self.sources[j % source_count]
                dz = height*(1+j//source_count)
                if not _path_equal(source, target, dz, region.tolerance):
                    reason = "Layer role, thickness, flow, mapping or ordered path geometry changes"
                    break
        result = None
        if reason is None:
            try:
                with p.audit.deadline(p.settings.arrival_time_limit, operation="instruction_shortcut_certificate"):
                    result = self._certify_cycle(count, height, region)
            except (ValueError, PlanningError) as exc:
                if isinstance(exc, PlanningError) and exc.code in ("CANCELLED", "LOG_STORAGE", "DISPLAY_STORAGE"):
                    raise
                reason = str(exc)
        if result is None:
            cursor.restore(consumed[1:])
            self.retry_after_material_collision(region, reason, next_layer=current[1][0].layer)
            p.audit.emit("shortcut_declined", "Homogeneous geometry needs ordinary instruction planning",
                         data={"chunk": self.chunk.id, "region": region.record(), "reason": reason})
            return None
        return self._copy_cycle(consumed, count, height, result)

    def _close_cycle(self, commands, height):
        p = self.planner
        destination = self.q0.copy()
        destination += height*self.joint_axis
        pose = p.kinematics.forward(destination)
        point = transform_points(np.linalg.inv(pose.frames[p.machine.bed]), pose.tip)
        route = p._travel_routes(destination, point, self.axis)
        if route is None:
            raise ValueError("No verified route closes the instruction cycle")
        extra, previous = [], p.q.copy()
        last = commands[-1]

        def append(q, point, kind, extrusion, requested):
            nonlocal previous
            seconds = max(.0001, requested, p.kinematics.duration(previous, q))
            extra.append(replace(last, joints=np.asarray(q).tolist(), point=np.asarray(point).tolist(),
                                 kind=kind, mode="transition", normal=self.axis.tolist(),
                                 extrusion=extrusion, seconds=seconds))
            previous = np.asarray(q)

        retracted = p._retracted
        if p.settings.retraction and not retracted:
            append(p.q, p.current_point, "retract", -p.settings.retraction, p.settings.retraction/20)
            retracted = True
        current = p.current_point
        for q in route:
            pose = p.kinematics.forward(q)
            part = transform_points(np.linalg.inv(pose.frames[p.machine.bed]), pose.tip)
            append(q, part, "travel", 0., np.linalg.norm(part-current)/p.settings.travel_speed)
            current = part
        if p.settings.retraction and retracted != self.retracted:
            append(previous, current, "unretract", p.settings.retraction, p.settings.retraction/20)
        return extra

    def _project_bounds(self,bounds):
        center=np.mean(bounds,axis=0);extent=(bounds[1]-bounds[0])*.5
        middle=float(center@self.axis);radius=float(extent@abs(self.axis))
        return middle-radius,middle+radius

    def _repair_template_transition(self, commands, shapes, origins, source_end, index, world):
        """Replan a nondeposition leg against the *previous cycle's* beads.

        The two-layer source can be valid when first printed but its direct
        travel can intersect bead material during later repeats.  A reusable
        cycle must therefore have its own safe travel.  Reuse the ordinary
        machine router and its collision sweeps, without ever altering the
        accepted deposition strokes or the real (already emitted) template.
        """
        p = self.planner
        command = commands[index]
        if command.kind not in ('travel', 'transform'):
            return None
        start_q = self.q0 if index == 0 else np.asarray(commands[index-1].joints)
        start_point = self.point0 if index == 0 else np.asarray(commands[index-1].point)
        end_q = np.asarray(command.joints)
        trial = copy(p)
        trial.audit = ProofAudit(p.audit)
        trial.world = world
        trial.q = np.asarray(start_q).copy()
        trial.current_point = np.asarray(start_point).copy()
        route = trial._travel_routes(end_q, np.asarray(command.point), np.asarray(command.normal))
        if route is None or len(route) < 2:
            return None
        if not np.allclose(route[-1], end_q, atol=1e-10, rtol=0):
            return None
        pieces = []
        previous = np.asarray(start_q)
        for q in route:
            q = np.asarray(q, dtype=float)
            pose = p.kinematics.forward(q)
            part_point = transform_points(np.linalg.inv(pose.frames[p.machine.bed]), pose.tip)
            kind = 'transform' if np.any(np.abs(q-previous)[p.kinematics.rotary]>1e-3) else 'travel'
            duration = max(1e-4, np.linalg.norm(part_point-start_point)/p.settings.travel_speed,
                           p.kinematics.duration(previous,q))
            pieces.append(replace(command, joints=q.tolist(), point=np.asarray(part_point).tolist(),
                                  kind=kind, mode='transition', extrusion=0., seconds=duration))
            start_point, previous = np.asarray(part_point), q
        if not np.allclose(pieces[-1].point, command.point, atol=min(1e-7,p.settings.position_tolerance),rtol=0):
            return None
        result = commands[:index]+pieces+commands[index+1:]
        if len(result)>4000:
            return None
        adjustment = len(pieces)-1
        shifted = {j if j<index else j+adjustment: shape
                   for j,shape in shapes.items() if j != index}
        inherited = origins[index]
        new_origins = origins[:index]+[inherited]*len(pieces)+origins[index+1:]
        return result,shifted,new_origins,source_end+(adjustment if index<source_end else 0)

    @timed('shortcut.certificate')
    def _certify_cycle(self, copies, height, region, *, _commands=None, _shapes=None,
                       _origins=None, _source_end=None, _repaired=frozenset()):
        p, kin = self.planner, self.planner.kinematics
        if _commands is None:
            commands = list(p.plan.instructions[self.start:])
            if not commands or len(commands) > 4000:
                raise ValueError("Instruction cycle exceeds its command budget")
            _source_end = len(commands)
            _shapes = {i: self.shapes[self.start+i] for i in range(len(commands))
                       if self.start+i in self.shapes}
            commands.extend(self._close_cycle(commands, height))
            _origins = list(range(len(commands)))
        else:
            commands = _commands
        if copies*len(commands) > 1_000_000 or len(commands)>4000:
            raise ValueError("Copied instruction output exceeds its command budget")
        joints = np.asarray([self.q0, *[c.joints for c in commands]])
        # A constant tilted bed is as translationally equivariant as an
        # untilted one: R_bed*axis is the carriage translation direction.
        # Retain the proven legacy pure-yaw family for a global-Z build axis.
        vertical_yaw=(np.array_equal(self.axis,[0.,0.,1.]) and np.all(joints[:,3:5]==0))
        constant_bed=np.allclose(joints[:,3:6],joints[0,3:6],atol=1e-10,rtol=0)
        if not (vertical_yaw or constant_bed):
            raise ValueError("The cycle changes its bed frame without a proven translation symmetry")
        final = self.q0.copy()
        final += height*self.joint_axis
        if not np.allclose(joints[-1], final, atol=1e-10, rtol=0):
            raise ValueError("The cycle does not close its joint state")
        shifted = joints.copy()
        shifted += copies*height*self.joint_axis
        if (np.any(np.minimum(joints.min(axis=0), shifted.min(axis=0)) < kin.minimum)
                or np.any(np.maximum(joints.max(axis=0), shifted.max(axis=0)) > kin.maximum)):
            raise ValueError("A repeated joint coordinate reaches its configured limit")

        # Gather the template's actual part-space traces, once.
        traces, shapes = {}, {}
        area = np.pi*(p.machine.filament_diameter/2)**2
        for i, command in enumerate(commands):
            p.audit.checkpoint()
            if command.kind != "extrude":
                continue
            start_point = self.point0 if i == 0 else np.asarray(commands[i-1].point)
            points, normals = _trace(p, joints[i], joints[i+1], start_point, command.point)
            if not (np.ptp(points@self.axis)<=1e-9
                    and np.allclose(normals,self.axis,atol=1e-10,rtol=0)):
                raise ValueError("The template deposition is not a translation along its chunk build axis "
                                 f"(command {i}, height span {np.ptp(points@self.axis):.3g} mm, "
                                 f"normal error {np.max(abs(normals-self.axis)):.3g}, "
                                 f"joints {joints[i].tolist()} -> {joints[i+1].tolist()})")
            length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            shape = _shapes.get(i)
            if shape is None or length <= 1e-7 or shape[0] != p.settings.layer_height:
                raise ValueError("Template material dimensions are unavailable or vary in height")
            width = command.extrusion*area/(length*shape[0])
            if not np.isclose(width, shape[1], atol=1e-9, rtol=1e-9):
                raise ValueError("Template extrusion does not match its accepted bead dimensions")
            traces[i], shapes[i] = (points, normals), (shape[0], width)

        proof_audit = ProofAudit(p.audit)
        proof_machine = p.machine.model_copy(update={"clearance": p.machine.clearance+1e-6,
                                                     "contact_allowance": p.machine.contact_allowance-1e-6})
        if proof_machine.contact_allowance <= 0:
            raise ValueError("No numerical clearance margin for the shortcut proof")
        # Kinematics are identical, while collision margins are slightly tighter.
        proof_kin = type(kin)(proof_machine)
        meshes = {name: {"vertices": mesh.vertices, "faces": mesh.faces}
                  for name, mesh in p.world.meshes.items()}
        world = CollisionWorld(proof_kin, p.settings, proof_audit, meshes)
        world.record_deposits = False
        support = MaterialSupport(p.settings, None)
        support.tolerance = max(0., support.tolerance-1e-6)
        # The normal planner certifies swept machine geometry against actual
        # oriented bead solids, not just their oversized sphere broad phase.
        # Give the speculative certificate the SAME conservative refinement.
        # Register again after every addition so the bead model covers every
        # sphere in the world; otherwise has_material_geometry() rejects it.
        world.register_material_geometry(support)
        cycle_bottom, cycle_top = np.inf, -np.inf
        def add_material(points,normals,thickness,width,affine):
            world.deposit_many(points[:-1],points[1:])
            if (affine and np.all(np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-8)
                    and np.array_equal(normals,np.broadcast_to(normals[0],normals.shape))):
                support.add(points[0],points[-1],normals[0],thickness,width)
            else:
                for a,b,up in zip(points[:-1],points[1:],normals[1:]):support.add(a,b,up,thickness,width)
            world.register_material_geometry(support)
        for i, (points, normals) in traces.items():
            thickness, width = shapes[i]
            previous_points = points-height*self.axis
            add_material(previous_points,normals,thickness,width,np.array_equal(joints[i,3:],joints[i+1,3:]))
            low,high=self._project_bounds(world.material_bounds)
            cycle_top = max(cycle_top, high+height)
            cycle_bottom = min(cycle_bottom, low+height)

        bounds = {c.name: [np.inf, -np.inf] for c in world.components}
        boxes = {c.name: [np.full(3,np.inf),np.full(3,-np.inf)] for c in world.components}
        moving = {}
        start_pose = kin.forward(self.q0)
        test_q = self.q0.copy()
        test_q += self.joint_axis
        lifted_pose = kin.forward(test_q)
        inverse_bed=np.linalg.inv(start_pose.frames[p.machine.bed])
        for c in world.components:
            delta = inverse_bed[:3,:3]@(lifted_pose.frames[c.name][:3, 3]-start_pose.frames[c.name][:3, 3])
            if np.allclose(delta, self.axis, atol=1e-10, rtol=0):
                moving[c.name] = True
            elif np.allclose(delta, 0., atol=1e-10, rtol=0):
                moving[c.name] = False
            else:
                raise ValueError("The configured component does not have a proven build-axis translation")

        sample_count = 0
        for i, command in enumerate(commands):
            p.audit.checkpoint()
            q0, q1 = joints[i:i+2]
            resolution = np.where(kin.rotary, p.settings.collision_step_deg, p.settings.collision_step_mm)
            poses = (kin.forward(q0), kin.forward(q1))
            spatial = max(np.linalg.norm(poses[1].frames[c.name][:3, 3]-poses[0].frames[c.name][:3, 3])
                          for c in p.machine.components)
            count = max(1, int(np.ceil(np.max(np.abs(q1-q0)/resolution))),
                        int(np.ceil(spatial/p.settings.collision_step_mm)))
            sample_count += count+1
            if sample_count > 100_000:
                raise ValueError("Instruction certificate exceeds its sweep sample budget")
            for fraction in np.linspace(0., 1., count+1):
                pose = kin.forward(q0+(q1-q0)*fraction)
                inverse=np.linalg.inv(pose.frames[p.machine.bed])
                for c in world.components:
                    matrix = inverse@pose.frames[c.name]
                    low, high = world.bounds[c.name]
                    center = transform_points(matrix, (low+high)/2)
                    extent = float(abs(matrix[:3,:3].T@self.axis)@((high-low)/2))
                    position = float(center@self.axis)
                    bounds[c.name][0] = min(bounds[c.name][0], position-extent)
                    bounds[c.name][1] = max(bounds[c.name][1], position+extent)
                    extent3=abs(matrix[:3,:3])@((high-low)/2)
                    boxes[c.name][0]=np.minimum(boxes[c.name][0],center-extent3)
                    boxes[c.name][1]=np.maximum(boxes[c.name][1],center+extent3)
            start_point = self.point0 if i == 0 else np.asarray(commands[i-1].point)
            contact = np.array([start_point, command.point])
            collision = world.sweep(q0, q1, contact, travel=command.kind != "extrude")
            if not collision.clear:
                # A valid *first* print of a template may contain a direct
                # non-extruding route that ceases to be safe after one more
                # cycle has been deposited.  Replan only that movement using
                # the regular collision-checked travel router in this virtual
                # world. No printed extrusion is altered, and all proofs are
                # restarted against the revised complete cycle.
                if (command.kind in ('travel','transform')
                        and _origins[i] not in _repaired):
                    repaired = self._repair_template_transition(
                        commands, _shapes, _origins, _source_end, i, world)
                    if repaired is not None:
                        new_commands,new_shapes,new_origins,new_source_end = repaired
                        p.audit.emit('shortcut_transition_repaired',
                            'Replanned a copied-cycle travel against already deposited template material',
                            level='DEBUG', data={'chunk':self.chunk.id,'layer':command.layer,
                                                 'source_command':_origins[i],
                                                 'new_legs':len(new_commands)-len(commands)+1,
                                                 'collision_pair':collision.pair})
                        return self._certify_cycle(copies,height,region,
                            _commands=new_commands,_shapes=new_shapes,_origins=new_origins,
                            _source_end=new_source_end,
                            _repaired=_repaired|{_origins[i]})
                # Do not waive actual collision, support or machine checks.
                raise ValueError(
                    "A template move collides with the preceding cycle or current cycle material "
                    f"(command={i}, layer={command.layer}, kind={command.kind}, "
                    f"reason={collision.reason}, pair={collision.pair}, "
                    f"fraction={collision.fraction:.5g})")
            if i in traces:
                points, normals = traces[i]
                thickness, width = shapes[i]
                # Direct contact from the prior cycle is sufficient. Requiring
                # all samples avoids depending on a bridge chosen in another path.
                probes=[];ups=[]
                for a, b, na, nb in zip(points[:-1], points[1:], normals[:-1], normals[1:]):
                    n = max(1, int(np.ceil(np.linalg.norm(b-a)/support.spacing)))
                    u = np.linspace(0., 1., n+1)[:, None]
                    probes.append(a+u*(b-a));ups.append(na+u*(nb-na))
                if not support.contacts(np.vstack(probes),np.vstack(ups),thickness).all():
                    raise ValueError("A repeated extrusion lacks direct material contact")
                add_material(points,normals,thickness,width,np.array_equal(q0[3:],q1[3:]))

        # Future copies see one previous cycle, already checked above.
        # All older cycles and the original prefix lie below these envelopes.
        margin = proof_machine.clearance+1e-6
        def translated_separation(moving_box,fixed_box):
            first,last=height*self.axis,copies*height*self.axis
            lo=moving_box[0]+np.minimum(first,last)
            hi=moving_box[1]+np.maximum(first,last)
            return bool(np.any(hi+margin<fixed_box[0]) or np.any(lo-margin>fixed_box[1]))
        for name, is_moving in moving.items():
            if not is_moving and name != p.machine.bed and not (
                    bounds[name][1]+margin < cycle_bottom+height
                    or bounds[name][0]-margin > cycle_top+copies*height
                    or translated_separation(world.material_bounds,boxes[name])):
                raise ValueError("Copied material can reach a fixed machine component")
        for name, is_moving in moving.items():
            if not is_moving:
                continue
            lowest = bounds[name][0]
            if lowest <= cycle_top-2*height+margin:
                raise ValueError("Older material can reach the template's swept component envelope")
            if lowest+height <= self.prefix_top+margin:
                raise ValueError("The fixed printed prefix can reach a repeated component envelope")
            for other, other_moves in moving.items():
                if other_moves:
                    continue
                if not (lowest+height > bounds[other][1]+margin
                        or bounds[name][1]+copies*height < bounds[other][0]-margin
                        or translated_separation(boxes[name],boxes[other])):
                    raise ValueError("A repeated component can meet a fixed machine component")

        # Certification is complete before any extra or repeated instruction is emitted.
        p.audit.emit("instruction_shortcut", "Certified a repeating printer instruction cycle",
                     data={"region": region.record(), "source_layers": [region.first_layer, region.first_layer+1],
                           "copies": copies, "cycle_height_mm": height, "template_instructions": len(commands),
                           "repaired_travel_transitions": len(_repaired),
                           "exact_bead_geometry_checked": True,
                           "sweep_samples_checked_once": sample_count,
                           "part_translation_axis": self.axis.tolist(),"joint_translation_axis":self.joint_axis.tolist(),
                           "proof": "build-axis-equivariant kinematics, closed joint cycle, interval limits, prior-cycle support and collision, older-material and fixed-component separation"})
        return CycleCertificate(commands,traces,shapes,commands[_source_end:],len(_repaired))

    def _copy_cycle(self, targets, copies, height, certificate):
        p = self.planner
        commands,traces,shapes=certificate.commands,certificate.traces,certificate.shapes
        all_beads = []
        extra = certificate.closure
        self._write(extra, {}, {}, 0., 0, self.sources[-1][0], all_beads)
        for copy in range(1, copies+1):
            p.audit.checkpoint()
            self._write(commands, traces, shapes, copy*height, copy*2,
                        self.sources[0][0]+copy*len(self.sources), all_beads)
        p.plan.stats["shortcut_instructions"] = p.plan.stats.get("shortcut_instructions", 0)+copies*len(commands)
        p.plan.stats["shortcut_layers"] = p.plan.stats.get("shortcut_layers", 0)+copies*2
        return CopyResult(targets, all_beads)

    def _copy_bulk(self, copies, height, certificate, path_block, *, tail=0):
        from .instruction_blocks import recipe, records
        from .planner import Instruction
        p = self.planner
        commands = certificate.commands
        extra = certificate.closure
        self._write(extra, {}, {}, 0., 0, self.sources[-1][0], [])
        start = len(p.plan.instructions)
        block = recipe(commands, copies, height, 1, 2, timing_guard=True,
                       point_axis=self.axis,joint_axis=self.joint_axis)
        p.audit.checkpoint()
        copied = [Instruction(**record) for record in records(block)]
        p.plan.instructions.extend(copied)
        final = copied[-1]
        p.q, p.current_point = np.asarray(final.joints), np.asarray(final.point)
        p._context.update(layer=final.layer, role=final.role)
        p._retracted = self.retracted
        offsets = np.arange(1, copies+1)[:,None]*height*self.axis
        p.world.copy_material(self.material_start, offsets)
        p.support.copy_material(self.support_start, offsets)
        if p.settings.instruction_shortcut_version >= 7 and p.world.material_geometry is p.support:
            p.world.register_material_geometry(p.support)
        p._bulk_cycles.append((start, len(p.plan.instructions), block))
        # The instruction array and physical deposited-material state are now
        # both committed. One event renders ALL copied instructions as a
        # discontinuous, instantaneous jump, never an animation of unfinished
        # copying. The same recipe is persisted in the state/recovery log.
        p.audit.set_state('planner', {'joints': p.q, 'point': p.current_point, 'context': p._context,
                                      'retracted': p._retracted, 'field_active': False,
                                      'contour_fallback': False, 'instruction_count': len(p.plan.instructions)})
        p.audit.emit('instruction_cycle', 'Copied the homogeneous layer range as one instruction block',
                     data={'start_index': start, 'count': len(copied), 'block': block},
                     visual={'instruction': asdict(final)})
        beads = [[start+copy*len(commands)+index, thickness, width]
                 for copy in range(copies) for index, (thickness, width) in certificate.shapes.items()]
        p.plan.stats['shortcut_instructions'] = p.plan.stats.get('shortcut_instructions', 0)+len(copied)
        p.plan.stats['shortcut_layers'] = p.plan.stats.get('shortcut_layers', 0)+copies*2
        if tail:
            beads.extend(append_terminal_copy(p, commands[:tail], certificate.traces, certificate.shapes,
                                              copies+1, height, self.axis, self.joint_axis))
        return CopyResult([], beads, path_block)

    def _write(self, commands, traces, shapes, dz, layer_delta, contour, beads):
        p = self.planner
        shift = dz*self.axis
        source_starts = [start-self.start for _, _, start in self.sources]
        for i, command in enumerate(commands):
            p.audit.checkpoint()
            p._context.update(layer=command.layer+layer_delta, role=command.role)
            source_path = max(0, int(np.searchsorted(source_starts, i, side="right"))-1)
            command_contour = contour+self.sources[source_path][0]-self.sources[0][0]
            p._path_index = command_contour
            q = np.asarray(command.joints).copy()
            q += dz*self.joint_axis
            point = np.asarray(command.point)+shift
            p._source_calculation = ({"template_instruction": self.start+i,
                                      "translation_mm": shift.tolist(),
                                      "equations": ["q_copy = q_template + joint_axis_translation",
                                                    "E_copy = E_template"],
                                      "template_extrusion_mm": command.extrusion}
                                     if dz and command.kind == "extrude" else None)
            with p.audit.scope(layer=p._context["layer"], contour=command_contour,
                               evaluation="instruction_shortcut", interpolated=bool(dz)):
                p._append(q, point, command.normal, command.kind, command.mode, command.extrusion,
                          command.seconds*(1+1e-9)+1e-9,bead_height=command.bead_height)
                if command.kind in ("retract", "unretract"):
                    p._retracted = command.kind == "retract"
                if i in traces:
                    points, normals = traces[i]
                    thickness, width = shapes[i]
                    p._deposit_trace(points+shift, normals, thickness, width, affine=False)
                    beads.append([len(p.plan.instructions)-1, thickness, width])
