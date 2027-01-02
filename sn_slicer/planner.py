from __future__ import annotations

from .performance import timed, profile_run

import hashlib
import math
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from itertools import chain
from collections import deque
import multiprocessing
import os
import re
import time

import numpy as np

from .audit import PlanningError, json_value
from .chunks import decompose
from .collision import CollisionWorld
from .contours import classify_contour, local_intent
from .geometry import allowed_path, section
from .kinematics import Kinematics
from .math3d import PATH_POSITION_EPSILON, angle, rigid_inverse_point, transform_points, unit
from .routing import find_route
from .preparation import certify_chunks, chunk_paths, has_curvature, prepare_parallel, prepare_remaining, read_paths
from .support import MaterialSupport, support_proposal
from .algorithm import ALGORITHM_REVISION, ALGORITHM_CHANGE_LOG
from .circle_path import fit_circle,circle_interpolator,circle_length,subdivision_tangent
from .local_motion import executed_extrusion_mode, field_requires_turn
from .position_budget import scaled_position_tolerance, length_ok

_DIRECT_INTERP_SAMPLES = np.array([.25, .5, .75], dtype=float)
_DIRECT_INTERP_SAMPLES_COL = _DIRECT_INTERP_SAMPLES[:, None]
_DIRECT_INTERP_ENDS_COL = np.array([[.25], [.75]], dtype=float)


def _normal_search_directions(normal):
    """Coarse full-azimuth normal cone around a reference build direction."""
    n=unit(np.asarray(normal))
    toward=np.array([0.,0.,1.])-n*n[2]
    if np.linalg.norm(toward)<1e-8:
        helper=np.array([1.,0.,0.]) if abs(n[0])<.8 else np.array([0.,1.,0.])
        toward=np.cross(n,helper)
    primary=unit(toward);secondary=unit(np.cross(n,primary))
    for degree in (6.,12.,15.,20.,30.,45.,60.,90.,120.,150.,180.):
        if degree>=180.:
            yield -n
            continue
        cone=np.cos(np.deg2rad(degree))*n
        radius=np.sin(np.deg2rad(degree))
        for azimuth in (0.,45.,90.,135.,180.,225.,270.,315.):
            phi=np.deg2rad(azimuth)
            yield unit(cone+radius*(np.cos(phi)*primary+np.sin(phi)*secondary))


@dataclass
class Instruction:
    kind: str
    joints: list[float]
    point: list[float]
    normal: list[float]
    seconds: float
    extrusion: float = 0
    chunk: str = ""
    layer: int = -1
    mode: str = "conventional"
    role: str = ""
    bead_height: float | None = None


@dataclass
class Plan:
    machine: dict
    settings: dict
    source: str
    source_sha256: str
    instructions: list[Instruction] = field(default_factory=list)
    complete: bool = False
    stats: dict = field(default_factory=dict)
    schema: int = 1
    preview: bool = False

    def to_dict(self):
        return json_value(asdict(self))


def hash_prepared_path(digest, chunk, path, mapped):
    digest.update(json.dumps([chunk.id, path.layer, path.role, path.thickness], separators=(",", ":")).encode())
    for value in (chunk.to_part, path.points, path.extrusion, mapped.points, mapped.normals, mapped.volume_scales, mapped.source_points):
        hash_array(digest, [] if value is None else value, "<f8")
    if path.widths is not None:
        digest.update(b'variable-widths');hash_array(digest,path.widths,'<f8')
    if path.front is not None:
        digest.update(b'lateral-deposition-front');hash_array(digest,path.front,'<f8')
    if path.annular_axis is not None:
        digest.update(b'periodic-radial-axis');hash_array(digest,path.annular_axis,'<f8')
    if mapped.thickness_scales is not None:
        digest.update(b'physical-layer-spacing');hash_array(digest,mapped.thickness_scales,'<f8')


def hash_array(digest, value, dtype):
    array = np.ascontiguousarray(value, dtype=dtype)
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())


def hash_path_block(digest, block):
    digest.update(b'canonical-section-instruction-block-v3')
    digest.update(json.dumps(block, sort_keys=True, separators=(',', ':')).encode())


class Planner:
    def __init__(self, document, machine, settings, audit, component_meshes=None):
        self.document, self.machine, self.settings, self.audit = document, machine, settings, audit
        audit.set_state("document", {"source": document.source, "sha256": document.digest, "translation": document.translation, "units": document.units, "vertices": document.mesh.vertices, "faces": document.mesh.faces})
        audit.set_state("machine", machine.model_dump())
        audit.set_state("settings", settings.model_dump())
        self.kinematics = Kinematics(machine)
        self.world = CollisionWorld(self.kinematics, settings, audit, component_meshes)
        self.support = MaterialSupport(settings, self.world.meshes.get(machine.bed))
        self.world.register_material_geometry(self.support)
        self._supported_path = None
        self._layer_thickness = settings.layer_height
        self._path_beads = []
        self._resume_material_cursor = (0,0)
        self.q = self.kinematics.home.copy()
        self.plan = Plan(machine.model_dump(), settings.model_dump(), document.source, document.digest)
        self.current_point = transform_points(np.linalg.inv(self.kinematics.forward(self.q).frames[machine.bed]), self.kinematics.forward(self.q).tip)
        self.fallback_count = 0
        self._fallback_reported = set()
        self._context = {"chunk": "", "layer": -1, "role": ""}
        self._path_index = -1
        self._retracted = False
        self._field_active = False
        self._contour_fallback = False
        self._field_adjustment = None
        self._fallback_anchor = None
        self._fallback_tangent = None
        self._last_source_tangent = None
        self._source_calculation = None
        self._verify_prefix = None
        self._bulk_cycles = []
        self._curve=None
        self._target_start_normal=None
        self._path_support=None
        self._schedule_interleaved=False
        self._quality_reported=set()
        self._parallel_instruction_mode = False
        self._atomic_chunk_schedule = False
        # Inclusive/exclusive bead intervals for each completed physical chunk.
        # Fast attached-chunk checks must use the recorded parent only, never
        # later siblings that happen to touch the same anchor coordinates.
        self._chunk_material_spans = {}
        self._chunk_material_ranges = {}  # Every task interval, including interleaved parent fronts.
        self._prepared_override = {}
        self._virtual_substrate = None
        audit.set_state("component_meshes", {name: {"vertices": mesh.vertices, "faces": mesh.faces} for name, mesh in self.world.meshes.items()})

    def _append(self, q, point, normal, kind, mode, extrusion=0, seconds=None, decision=None, bead_height=None):
        requested_time = seconds or 0
        joint_times = self.kinematics.joint_durations(self.q, q)
        seconds = max(1e-4, max(joint_times, default=0), requested_time)
        instruction = Instruction(kind, np.asarray(q).tolist(), np.asarray(point).tolist(), np.asarray(normal).tolist(), seconds, float(extrusion), mode=mode, bead_height=bead_height, **self._context)
        rotating = [axis.name for axis, before, after in zip(self.machine.axes, self.q, q)
                    if any(operation.kind == 'rotate' for operation in axis.transforms) and abs(after-before) > 1e-6]
        index = len(self.plan.instructions)
        if self._verify_prefix is not None and index < len(self._verify_prefix):
            saved = self._verify_prefix[index]
            labels = lambda i: (i.kind, i.chunk, i.layer, i.mode, i.role)
            numbers = lambda i: [*i.joints, *i.point, *i.normal, i.seconds, i.extrusion]
            # Legacy commands have no recorded height to compare. A known
            # physical height must not disappear or change on verification.
            height_changed = (saved.kind == "extrude" and saved.bead_height is not None
                              and (instruction.bead_height is None or not np.isclose(
                                  saved.bead_height, instruction.bead_height, rtol=1e-11, atol=1e-10)))
            if (labels(saved) != labels(instruction) or height_changed
                    or len(saved.joints) != len(instruction.joints)
                    or not np.allclose(numbers(saved), numbers(instruction), rtol=1e-11, atol=1e-10)):
                boundary = getattr(self, '_verification_boundary', 0)
                message = f"Saved and reproduced commands differ at instruction {index+1}."
                if boundary:
                    message += (f" The original journal has a checkpoint at {boundary} instructions."
                                " Replanning from it may change later commands.")
                else:
                    message += " Start a fresh slice with the current engine."
                raise PlanningError("RESUME_PREFIX_MISMATCH", message, instruction=index+1,
                                    checkpoint_instructions=boundary, expected=asdict(saved),
                                    actual=asdict(instruction), bead_height_changed=bool(height_changed))
        axes = [a.name for a in self.machine.axes]
        math = {"joint_coordinates": dict(zip(axes, q)), "seconds": seconds, "relative_filament_mm": extrusion}
        if self.settings.instruction_math:
            # Inverse-time feed follows the export convention adapted from
            # main.ipynb cell 17, lines 118-123.
            pose = self.kinematics.forward(q)
            bed = pose.frames[self.machine.bed]
            part_tip = transform_points(np.linalg.inv(bed), pose.tip)
            length = float(np.linalg.norm(np.asarray(point)-self.current_point))
            area = np.pi*(self.machine.filament_diameter/2)**2
            math["instruction_calculations"] = {
                "kinematics": {"equations": ["q(u) = q0 + u*(q1 - q0)", "TCP_world = T_tool(q1) * TCP_local", "TCP_part = inverse(T_bed(q1)) * TCP_world"],
                               "q0": self.q, "q1": q, "tool_matrix": pose.frames[self.machine.tool], "bed_matrix": bed,
                               "tcp_local": self.machine.tcp, "tcp_world": pose.tip, "tcp_part": part_tip, "target_part": point,
                               "endpoint_error_mm": float(np.linalg.norm(part_tip-point))},
                "timing": {"equations": ["d_j = abs(q1_j - q0_j); v_j = configured speed or 40",
                                         "t_j = 0 for d_j < 1e-7; otherwise setup_j + d_j/v_j without acceleration",
                                         "With acceleration: setup_j + 2*sqrt(d_j/a_j) when d_j < v_j^2/a_j, else setup_j + d_j/v_j + v_j/a_j",
                                         "t = max(0.0001, max(t_j), t_requested); G93 F = 60/t"],
                           "requested_time_equation": "abs(E)/20" if kind in ("retract", "unretract") else "executed_arc_length/speed" if kind == "extrude" else "norm(target - start)/speed",
                           "requested_seconds": requested_time, "move_length_mm": length,
                           "requested_speed_mm_s": self.settings.print_speed if kind == "extrude" else self.settings.travel_speed if kind in ("travel", "transform") else 20,
                           "axes": {axis.name: {"delta": abs(end-start), "speed": axis.speed or 40,
                                                "acceleration": axis.acceleration, "setup_seconds": axis.setup_seconds, "seconds": duration}
                                    for axis, start, end, duration in zip(self.machine.axes, self.q, q, joint_times)},
                           "seconds": seconds, "inverse_time_feed": 60/seconds},
                "filament": {"equation": "A_filament = pi*(diameter/2)^2; V_command = E*A_filament",
                             "area_mm2": area, "E_mm": extrusion, "signed_volume_mm3": extrusion*area},
            }
            if decision is not None:
                math["instruction_calculations"]["motion_selection"] = decision
            if kind == "extrude" and self._source_calculation is not None:
                math["instruction_calculations"]["source_extrusion"] = self._source_calculation
        self.plan.instructions.append(instruction)
        if hasattr(self, '_parallel_contours'):
            self._parallel_contours.append(int(self._path_index))
        self.q = np.array(q, copy=True)
        self.current_point = np.array(point, copy=True)
        self.audit.set_state("planner", {"joints": self.q, "point": self.current_point, "context": self._context, "retracted": self._retracted, "field_active": self._field_active, "contour_fallback": self._contour_fallback, "instruction_count": len(self.plan.instructions)})
        self.audit.emit("instruction", f"{kind} · {mode} · {self._context['chunk']}", data={"index": len(self.plan.instructions)-1, "instruction": asdict(instruction), "rotating_axes": rotating}, math=math, visual={"instruction": asdict(instruction), "index": len(self.plan.instructions)-1})
        if self._verify_prefix is not None and len(self.plan.instructions) == len(self._verify_prefix):
            self.audit.emit("resume", "Saved instruction prefix verified. Continuing slicing.", data={"instructions": len(self.plan.instructions)})
            self._verify_prefix = None

    @staticmethod
    def _selection_math(candidate):
        return {"equations": ["position error = norm(TCP_world - T_bed * target)",
                              "orientation error = angle(tool_up_world, R_bed * target_normal)",
                              "rotary tangent error = angle(tool_tangent_world, R_bed * target_tangent)"],
                "arrival_joints": candidate.pose.q, "score": candidate.score,
                "position_error_mm": candidate.position_error, "orientation_error_deg": candidate.orientation_error,
                "tangent_error_deg": candidate.tangent_error, "rotary_constraint": candidate.rotary}

    def _candidates(self, point, normal, tangent, rotary, broad=False, numerical=False, expand=True):
        # All ordinary generic IK endpoints obey the requested normal cone.
        # A proved rigid-envelope collision excludes the entire seed family,
        # not just one converged posture. Adjusted-normal recovery stays open.
        if (getattr(self,'_verify_prefix',None) is None and not getattr(self.kinematics,'wrist_sequence',None)
                and not getattr(self.kinematics,'analytic_cartesian',False)):
            from .normal_clearance import rigid_tool_normal_obstruction
            certificate=rigid_tool_normal_obstruction(self.kinematics,self.world,point,normal,self.settings.orientation_tolerance)
            if certificate:
                self.plan.stats['certified_ik_families_skipped']=self.plan.stats.get('certified_ik_families_skipped',0)+1
                self.audit.emit('ik_collision_sector_rejected','Skipped a provably colliding nominal IK family',level='DEBUG',data=certificate)
                return []
        candidates = self.kinematics.solve(point, normal, tangent, self.q, self.settings, self.audit, rotary=rotary, broad=broad,force_numeric=numerical)
        if not candidates and not broad and expand:
            candidates = self.kinematics.solve(point, normal, tangent, self.q, self.settings, self.audit, rotary=rotary, broad=True,force_numeric=numerical)
        return candidates

    def _optional_numerical_candidates(self,point,normal,tangent,rotary):
        try:
            with self.audit.optional_search_deadline():
                return self._candidates(point,normal,tangent,rotary,broad=True,numerical=True)
        except PlanningError as exc:
            if exc.code!='SEGMENT_TIME_LIMIT':raise
            self.audit.checkpoint()
            return []

    def _preferred_clearance_candidates(self,point,normal,tangent,rotary,mode,deposition=False):
        """Search the zero geometric-cost family before accepting a worse one."""
        from .quality import ideal_geometry, candidate_quality,canonical_normal_preference
        from .wrist import upright_wrist
        from .normal_clearance import bed_arm_normal_obstruction
        from .kinematics import Candidate
        preferred=[];aligned_support={};colliding_endpoints=set()
        if not self.kinematics.wrist_sequence:return preferred
        constrained=rotary and not self.settings.allow_planar_fallback
        selected='planar_fallback' if rotary and not constrained and mode!='quality_fallback' else mode
        support=self.deposition_support
        physical=self._actual_point() if deposition else None
        alignment_contact=(np.array([self.current_point,physical]) if deposition else None)
        yaws=(0.,90.,180.,270.,45.,135.,225.,315.,22.5,67.5,112.5,157.5,202.5,247.5,292.5,337.5)
        per_yaw_limit=max(1,64//len(yaws))
        previous_contacts_cache=getattr(support,'_contacts_cache',None)
        support._contacts_cache={}
        try:
            profile=getattr(self,'_height_profile',None)
            pieces=max(1,int(profile.get('pieces',1))) if isinstance(profile,dict) else 1
            divisor=max(1,pieces)*(3 if pieces>1 else 1)
            preferred_slice=max(1.,self.settings.segment_time_limit*.35/divisor)
            with self.audit.optional_search_deadline(preferred_slice):
                n=unit(normal)
                from itertools import zip_longest
                viable_cache={}
                def viable(target):
                    key=np.asarray(target,dtype=float).tobytes()
                    if key in viable_cache:return viable_cache[key]
                    self.audit.checkpoint()
                    # Rbed*n=ez and an upright head imply carriage Z=P.n-TCPz,
                    # independent of yaw. This only prunes this exact upright
                    # family; general postures remain in the ordinary search.
                    z=float(np.dot(point,target)-self.machine.tcp[2])
                    result=(self.kinematics.minimum[2]-1e-7<=z<=self.kinematics.maximum[2]+1e-7
                            and not bed_arm_normal_obstruction(self.kinematics,self.world,point,target,0.)
                            and (not deposition or self.world.axisymmetric_tool_material_clear(point,target,point) is not False))
                    viable_cache[key]=result
                    return result
                witness_streams=[]
                if deposition:
                    references=[n]
                    if self._target_start_normal is not None and angle(n,self._target_start_normal)>1e-5:
                        references.append(self._target_start_normal)
                    for reference in references:
                        witness_streams.append(support.iter_normal_proposals(point,reference,self._layer_thickness,
                                                                             audit=self.audit,admissible=viable))
                def targets():
                    witness_first=deposition and self._supported_path is None
                    if not witness_first:yield n
                    # Cheap full-azimuth coverage precedes lazy witness
                    # generation, so one slow witness cannot consume the
                    # bounded search deadline before other supported tilts.
                    yield from _normal_search_directions(n)
                    for group in zip_longest(*witness_streams):
                        for target in group:
                            if target is not None:yield target
                    if witness_first:yield n
                for target in targets():
                    if not viable(target):continue
                    if deposition:
                        from .quality import deposition_height
                        reference=self._target_start_normal if self._target_start_normal is not None else n
                        deviation=max(angle(target,n),angle(target,reference))
                        height=deposition_height(self._layer_thickness,deviation)
                        if not support.contacts(np.array([point]),np.array([target]),height)[0]:continue
                    t=np.asarray(tangent)-target*np.dot(tangent,target)
                    if np.linalg.norm(t)<1e-8:continue
                    target_rejected=False
                    for yaw in yaws:
                        yaw_count=0
                        for c in upright_wrist(self.kinematics,point,target,t,self.q,self.settings,self.audit,constrained,yaw):
                            error=angle(c.pose.up,c.pose.frames[self.machine.bed][:3,:3]@n)
                            if constrained:
                                tangent_error=angle(c.pose.frames[self.machine.tool][:3,:3]@self.kinematics.tool_tangent,
                                                    c.pose.frames[self.machine.bed][:3,:3]@unit(t))
                                if tangent_error>self.settings.orientation_tolerance:continue
                            else:tangent_error=0.
                            aligned_key=(np.round(c.pose.frames[self.machine.bed][:3,:3].T@c.pose.up,12).tobytes()
                                         if deposition and self._curve is None else None)
                            # This read-only target family is straight-line
                            # support screened by its rounded build normal.
                            # A cached rejection is final for every yaw alias;
                            # do not repeat the expensive endpoint collision
                            # check or the support trace for each alias.
                            if aligned_key is not None and aligned_support.get(aligned_key) is False:
                                self.plan.stats['identical_aligned_support_reuses']=self.plan.stats.get('identical_aligned_support_reuses',0)+1
                                target_rejected=True;break
                            if not ideal_geometry(c):continue
                            if c.endpoint_key is not None and c.endpoint_key in colliding_endpoints:
                                self.plan.stats['equivalent_collision_rejections']=self.plan.stats.get('equivalent_collision_rejections',0)+1
                                continue
                            if not self._endpoint_clear(c.pose,point).clear:
                                if c.endpoint_key is not None:colliding_endpoints.add(c.endpoint_key)
                                continue
                            candidate=Candidate(c.pose,c.score,c.position_error,error,tangent_error,constrained,True,
                                                error>self.settings.orientation_tolerance,c.endpoint_key,
                                                canonical_normal_preference(c,n,error))
                            candidate_mode='quality_fallback' if candidate.degraded else selected
                            if aligned_key is not None:
                                # Within this read-only search, all inputs
                                # to the proposed straight-line support
                                # screen are fixed except this normal.
                                # Collapse last-bit FK aliases without
                                # hiding a physically distinct normal.
                                key=aligned_key
                                if key not in aligned_support:
                                    try:
                                        self._aligned_support(candidate,self.current_point,point,
                                            self._target_start_normal if self._target_start_normal is not None else n,n)
                                        aligned_support[key]=True
                                    except PlanningError as exc:
                                        if exc.code not in ('UNSUPPORTED_MOTION','UNSUPPORTED_DEPOSITION'):raise
                                        aligned_support[key]=False
                                else:self.plan.stats['identical_aligned_support_reuses']=self.plan.stats.get('identical_aligned_support_reuses',0)+1
                                if not aligned_support[key]:
                                    target_rejected=True;break
                            direct_clear=False
                            if deposition:
                                q_align=candidate.pose.q.copy()
                                bed_pose=candidate.pose.frames[self.machine.bed]
                                tool_pose=candidate.pose.frames[self.machine.tool]
                                q_align[:3]=transform_points(bed_pose,physical)-tool_pose[:3,:3]@np.asarray(self.machine.tcp)
                                if (np.all(q_align>=self.kinematics.minimum-1e-7)
                                        and np.all(q_align<=self.kinematics.maximum+1e-7)):
                                    direct_clear=self.world.sweep(self.q,q_align,alignment_contact,travel=True).clear
                            preferred.append((candidate,candidate_mode,direct_clear))
                            yaw_count+=1
                            if yaw_count>=per_yaw_limit or len(preferred)>=64:break
                        if target_rejected:break
                        if len(preferred)>=64:break
                    if target_rejected:continue
                    if preferred:break
                if (not preferred and bed_arm_normal_obstruction(
                        self.kinematics,self.world,point,n,self.settings.orientation_tolerance) is None):
                    # This fallback keeps only ideal_geometry postures, so it needs
                    # only the ordinary orientation-tolerance ring, never the
                    # full quality-fallback sweep of large tilts.
                    for options,candidate_mode in self._normal_clearance_groups(
                            point,normal,tangent,constrained,selected,
                            limit=self.settings.orientation_tolerance):
                        preferred.extend((c,candidate_mode,False) for c in options if ideal_geometry(c))
                        if len(preferred)>=64:break
        except PlanningError as exc:
            if exc.code!='SEGMENT_TIME_LIMIT':raise
            self.audit.checkpoint()
        finally:
            support._contacts_cache=previous_contacts_cache
        return [(candidate,mode) for candidate,mode,_ in
                sorted(preferred,key=lambda item:(not item[2],candidate_quality(item[0])))]

    def _retract(self, undo=False):
        if self.settings.retraction <= 0 or self._retracted == (not undo):
            return
        amount = self.settings.retraction*(1 if undo else -1)
        self._retracted = not undo
        self._append(self.q, self.current_point, [0, 0, 1], "unretract" if undo else "retract", "transition", extrusion=amount, seconds=abs(amount)/20)

    def _supported_straight_postures(self, point, normal, tangent, start_normal, rotary):
        """Search bounded supported build directions over a straight stroke.

        The coarse normal cone and earlier-material witnesses apply to planar
        wall strokes as well as field-active strokes; every candidate still
        passes the ordinary exact support, motion, collision and reach checks.
        """
        from itertools import islice, zip_longest
        from .quality import candidate_quality, deposition_height

        support = self.deposition_support
        start = self._actual_point()
        length = float(np.linalg.norm(point-start))
        count = max(5, int(np.ceil(length/support.spacing))+1)
        fractions = np.linspace(0., 1., count)[:, None]
        centers = start+fractions*(point-start)
        references = (1.-fractions)*start_normal+fractions*normal
        if np.any(np.linalg.norm(references, axis=1)<1e-8):
            return []
        references = unit(references)
        height = self._layer_thickness
        settings, kin = self.settings, self.kinematics
        results = []
        tried = set()
        directions_tried = 0
        try:
            with self.audit.optional_search_deadline(max(.25, min(4., settings.segment_time_limit*.25))):
                streams = (chain(_normal_search_directions(direction),
                                 islice(support.iter_normal_proposals(site, direction, height, audit=self.audit), 32))
                           for site, direction in ((start, start_normal), (point, normal)))
                directions = chain(((normal, start_normal),), zip_longest(*streams))
                for pair in directions:
                    for build in pair:
                        if build is None or build.tobytes() in tried:
                            continue
                        tried.add(build.tobytes())
                        self.audit.checkpoint()
                        error = float(np.degrees(np.arccos(np.clip(references @ build, -1., 1.))).max())
                        proposed = (height if error<=settings.orientation_tolerance+1e-6
                                    else deposition_height(height, error))
                        ups = np.broadcast_to(build, centers.shape)
                        if not support.contacts(centers, ups, proposed).all():
                            continue
                        accepted = False
                        for candidate in kin.solve(point, build, tangent, self.q, settings, self.audit, rotary=rotary):
                            pose = candidate.pose
                            actual_build = pose.frames[self.machine.bed][:3,:3].T@pose.up
                            # The contact screen above is valid for the requested
                            # build normal. Do not retain a solve result whose
                            # actual posture missed that normal beyond the
                            # ordinary orientation tolerance.
                            if angle(actual_build, build) > settings.orientation_tolerance+1e-6:
                                continue
                            more = angle(pose.up, pose.frames[self.machine.bed][:3,:3]@normal)
                            results.append(replace(candidate, orientation_error=more,
                                                   degraded=more>settings.orientation_tolerance))
                            accepted = True
                        if accepted:
                            directions_tried += 1
                        # One wrist family can return several equivalent joint
                        # branches. Keep searching other supported build normals
                        # instead of filling the whole list from only one or two.
                        if directions_tried >= 8 or len(results) >= 24:
                            break
                    if directions_tried >= 8 or len(results) >= 24:
                        break
        except PlanningError as exc:
            if exc.code != 'SEGMENT_TIME_LIMIT':
                raise
            self.audit.checkpoint()
        return sorted(results, key=candidate_quality)

    def _spatial_contact_candidates(self,point,normal,tangent,reference):
        """Within existing position fidelity, propose contact and clear access.

        Source annotations/references remain unchanged. These are proposals;
        the ordinary executed-motion checks must still accept the result.
        """
        from .wrist import upright_wrist
        from .quality import pose_quality,candidate_quality,canonical_normal_preference
        from .kinematics import Candidate
        if self._curve is not None:return []
        result=[];seen=set()
        begin=self._actual_point()
        allowed_motion=1.05*float(np.linalg.norm(point-self.current_point))
        def bounded_goal(value):
            delta=value-begin;distance=float(np.linalg.norm(delta))
            if distance>allowed_motion:
                value=begin+delta*(max(0.,allowed_motion-1e-12)/distance)
            return value if np.linalg.norm(value-point)<=self.settings.position_tolerance+1e-7 else None
        if not self.kinematics.wrist_sequence:
            from .deposition_routes import TargetRouteSpace
            kin, settings = self.kinematics, self.settings
            current = kin.forward(self.q)
            current_normal = current.frames[self.machine.bed][:3,:3].T @ current.up
            local = TargetRouteSpace.at(point, current_normal, tangent)
            directions = [local.up, normal, local.forward, local.side]
            directions.extend(unit(a+b) for a, b in ((local.up, local.forward), (local.up, -local.forward),
                                                     (local.up, local.side), (local.up, -local.side),
                                                     (local.forward, local.side), (local.forward, -local.side)))
            try:
                with self.audit.optional_search_deadline(min(3., settings.segment_time_limit*.15)):
                    for fraction in (-.25, .25, -.5, .5, -1., 1.):
                        for direction in directions:
                            shifted = bounded_goal(point + fraction*settings.position_tolerance*direction)
                            if shifted is None or shifted.tobytes() in seen:continue
                            seen.add(shifted.tobytes())
                            held = kin.generic_ik.affine_continuation(shifted, normal, tangent, self.q, settings)
                            pose = (held.pose if held is not None and held.position_error <= 1e-7
                                    else kin.generic_ik.project_tcp(shifted, self.q, self.audit))
                            if pose is None:continue
                            bed = pose.frames[self.machine.bed]
                            nominal = transform_points(bed, point)
                            distance = float(np.linalg.norm(pose.tip-nominal))
                            if distance > settings.position_tolerance+1e-9:continue
                            error = angle(pose.up, bed[:3,:3]@normal)
                            result.append(Candidate(pose, pose_quality(kin, pose, nominal, self.q),
                                                    distance, error, 0., False, True,
                                                    error>settings.orientation_tolerance))
            except PlanningError as exc:
                if exc.code != 'SEGMENT_TIME_LIMIT':raise
                self.audit.checkpoint()
            return sorted(result, key=candidate_quality)

        def assess(candidate,actual):
            pose=candidate.pose;world_target=transform_points(pose.frames[self.machine.bed],point)
            error=float(np.linalg.norm(pose.tip-world_target))
            if error>self.settings.position_tolerance+1e-7:return
            physical=transform_points(np.linalg.inv(pose.frames[self.machine.bed]),pose.tip)
            if np.linalg.norm(physical-begin)>allowed_motion+1e-10:return
            if not self.world.check_pose(pose,point).clear:return
            try:self._aligned_support(candidate,self.current_point,actual,reference,normal)
            except PlanningError as exc:
                if exc.code not in ('UNSUPPORTED_MOTION','UNSUPPORTED_DEPOSITION'):raise
                return
            start=pose.q.copy();start[:3]=transform_points(pose.frames[self.machine.bed],begin)-pose.frames[self.machine.tool][:3,:3]@np.asarray(self.machine.tcp)
            if np.any(start<self.kinematics.minimum) or np.any(start>self.kinematics.maximum):return
            if not self.world.check_pose(self.kinematics.forward(start),begin).clear:return
            deviation=angle(pose.up,pose.frames[self.machine.bed][:3,:3]@normal)
            result.append(Candidate(pose,pose_quality(self.kinematics,pose,world_target,self.q),error,deviation,0.,False,True,
                                    deviation>self.settings.orientation_tolerance,candidate.endpoint_key,
                                    canonical_normal_preference(candidate,normal,deviation)))
        try:
            with self.audit.optional_search_deadline(6.):
                # First preserve the original normal-only offset order.  A
                # short source edge can also end just inside a moving arm/
                # nozzle clearance boundary; an equal bounded offset back
                # along the edge tangent (within position_tolerance) is a
                # valid source-fidelity proposal and must be checked by the
                # same endpoint, interpolation and support gates below.
                offset_directions=[unit(normal)]
                if np.linalg.norm(tangent)>1e-10:
                    offset_directions.append(-unit(tangent))
                # A downward/tilted wall contact can reject the upright wrist
                # family even when the accepted posture is clear a bounded
                # distance back along the edge.  Test that checked held
                # posture first; ordinary upright results still take priority
                # when they complete, and assess() keeps every physical gate.
                held_results=[]
                pose0=self.kinematics.forward(self.q)
                bed0=pose0.frames[self.machine.bed]
                head0=pose0.frames[self.machine.tool][:3,:3]
                for direction in offset_directions:
                    for fraction in (.25,.5,1.):
                        for sign in (-1.,1.):
                            shifted=bounded_goal(point+sign*fraction*self.settings.position_tolerance*direction)
                            if shifted is None:continue
                            q=self.q.copy()
                            q[:3]=transform_points(bed0,shifted)-head0@np.asarray(self.machine.tcp)
                            if np.any(q<self.kinematics.minimum) or np.any(q>self.kinematics.maximum):continue
                            pose=self.kinematics.forward(q)
                            key=pose.q.tobytes()
                            if key in seen:continue
                            seen.add(key)
                            nominal=transform_points(pose.frames[self.machine.bed],point)
                            distance=float(np.linalg.norm(pose.tip-nominal))
                            if distance>self.settings.position_tolerance+1e-9:continue
                            deviation=angle(pose.up,pose.frames[self.machine.bed][:3,:3]@normal)
                            assess(Candidate(pose,pose_quality(self.kinematics,pose,nominal,self.q),
                                             distance,deviation,0.,False,True,
                                             deviation>self.settings.orientation_tolerance),shifted)
                held_results,result=result,[]
                for direction in offset_directions:
                  for fraction in (.25,.5,1.):
                    for sign in (-1.,1.):
                        shifted=bounded_goal(point+sign*fraction*self.settings.position_tolerance*direction)
                        if shifted is None:continue
                        targets=[]
                        for n in (normal,reference):
                            targets.extend(self.deposition_support.normal_proposals(shifted,n,self._layer_thickness,limit=24,audit=self.audit))
                        for n in targets:
                            # A circular tool body has the same part-frame
                            # volume at fixed TCP/up for every wrist winding
                            # and bed/head yaw. Reject only actual material
                            # obstruction; a clear result grants no acceptance.
                            if (self.world.axisymmetric_tool_material_clear(shifted,n,point) is False
                                    or self.world.axisymmetric_tool_material_clear(begin,n,begin) is False):
                                self.plan.stats['axisymmetric_tool_rejections']=self.plan.stats.get('axisymmetric_tool_rejections',0)+1
                                continue
                            t=tangent-n*np.dot(n,tangent)
                            if np.linalg.norm(t)<1e-8:continue
                            for yaw in (0.,90.,180.,270.,45.,135.,225.,315.):
                                for c in upright_wrist(self.kinematics,shifted,n,t,self.q,self.settings,self.audit,False,yaw):
                                    if c.endpoint_key in seen:continue
                                    seen.add(c.endpoint_key);assess(c,shifted)
                                    if result:
                                        # Preserve axial contact while moving
                                        # the error onto the nozzle axis: this
                                        # can reduce both angle and distance.
                                        up=c.pose.frames[self.machine.bed][:3,:3].T@c.pose.up
                                        projected=bounded_goal(point+np.dot(shifted-point,up)*up)
                                        if projected is not None:
                                            q=c.pose.q.copy();q[:3]=transform_points(c.pose.frames[self.machine.bed],projected)-c.pose.frames[self.machine.tool][:3,:3]@np.asarray(self.machine.tcp)
                                            if np.all(q>=self.kinematics.minimum) and np.all(q<=self.kinematics.maximum):
                                                assess(Candidate(self.kinematics.forward(q),(),0.,0.,0.,False),projected)
                                        return sorted(result,key=candidate_quality)
        except PlanningError as exc:
            if exc.code!='SEGMENT_TIME_LIMIT':raise
            self.audit.checkpoint()
            if 'held_results' in locals() and held_results:
                return sorted(held_results,key=candidate_quality)
        if 'held_results' in locals() and held_results and not result:
            return sorted(held_results,key=candidate_quality)
        return sorted(result,key=candidate_quality)

    def _world_pose(self, point, up, seed):
        tangent = np.cross(up, [1., 0, 0])
        if np.linalg.norm(tangent) < 1e-6:
            tangent = np.array([0., 1, 0])
        held = self.kinematics.generic_ik.affine_continuation(point, up, tangent, seed, self.settings, world=True)
        if held is not None:
            return held.pose.q
        options = self.kinematics.solve(point, up, tangent, seed, self.settings, self.audit, world=True)
        return options[0].pose.q if options else None

    def _fixed_tcp_rotary_route(self,start,destination,point,sweep):
        """Checked rotary recipes on the proven wrist's fixed-part-TCP manifold."""
        import itertools
        recipes=[[destination]]
        for order in itertools.permutations((3,4,5)):
            for head_first in (False,True):
                state=start.copy();recipe=[]
                groups=([*range(6,len(state))],list(order)) if head_first else (list(order),[*range(6,len(state))])
                for group in groups:
                    for axis in group:
                        if abs(state[axis]-destination[axis])<=1e-8:continue
                        state=state.copy();state[axis]=destination[axis];recipe.append(state)
                recipes.append([*recipe,destination])
        seen=set();candidates=[]
        from .position_budget import global_position_tolerance
        # Travel waypoints follow the configured global accuracy, not the
        # microscopic source-edge budget active during deposition arrival.
        # Using that local cap here subdivides one rotary recipe into hundreds
        # of waypoints; collision sweeps still check every actual leg.
        tolerance=min(global_position_tolerance(self),self.settings.chord_tolerance)
        def project(q):
            self.audit.checkpoint();pose=self.kinematics.forward(q)
            result=q.copy()
            result[:3]=transform_points(pose.frames[self.machine.bed],point)-pose.frames[self.machine.tool][:3,:3]@np.asarray(self.machine.tcp)
            if np.any(result<self.kinematics.minimum) or np.any(result>self.kinematics.maximum):return None
            return result
        for recipe in recipes:
            key=tuple(q[3:].tobytes() for q in recipe)
            if key in seen:continue
            seen.add(key);errors=[]
            def refine(a,b,depth=0):
                self.audit.checkpoint()
                actual,_=self.kinematics.part_poses(a+np.array([.25,.5,.75])[:,None]*(b-a))
                error=float(np.linalg.norm(actual-point,axis=1).max())
                if error<=tolerance:errors.append(error);return [b]
                if depth>=12:return None
                middle=project((a+b)*.5)
                if middle is None:return None
                left=refine(a,middle,depth+1)
                if left is None:return None
                right=refine(middle,b,depth+1)
                return None if right is None else [*left,*right]
            route=[];previous=start;valid=True
            for target in recipe:
                origin=previous
                count=max(1,int(np.ceil(np.max(abs(target[3:]-origin[3:]))/min(2.,self.settings.collision_step_deg))))
                if len(route)+count>4096:valid=False;break
                for fraction in np.linspace(0.,1.,count+1)[1:]:
                    q=project(origin+(target-origin)*fraction)
                    if q is None:valid=False;break
                    if np.array_equal(q[3:],destination[3:]):q=destination.copy()
                    refined=refine(previous,q)
                    if refined is None or len(route)+len(refined)>4096:valid=False;break
                    for state in refined:
                        if not np.array_equal(previous,state):route.append(state)
                        previous=state
                if not valid:break
            if valid and route:
                prior=start;cost=0.
                for q in route:cost+=self.kinematics.time_score(prior,q);prior=q
                candidates.append((cost,route,max(errors,default=0.)))
        for _,route,error in sorted(candidates,key=lambda item:item[0]):
            previous=start;clear=True
            for q in route:
                if not sweep(previous,q).clear:clear=False;break
                previous=q
            if clear:
                self.audit.emit('fixed_tcp_rotary_route','Held the part-space nozzle point through checked rotary waypoints',level='DEBUG',
                    data={'waypoints':len(route),'maximum_sampled_tcp_error_mm':error,'position_limit_mm':tolerance})
                return route
        return None

    def _held_lift(self, destination, sweep):
        """Retract along the actual tool up-vector, translate, then approach."""
        kin = self.kinematics
        if self.settings.travel_lift <= 0 or not kin.generic_ik.affine_translation_axes:
            return None
        waypoints = []
        for q in (self.q, destination):
            pose = kin.forward(q)
            bed = pose.frames[self.machine.bed]
            tip = transform_points(np.linalg.inv(bed), pose.tip)
            up = bed[:3,:3].T@pose.up
            tangent = bed[:3,:3].T@pose.frames[self.machine.tool][:3,:3]@kin.tool_tangent
            lifted = kin.generic_ik.affine_continuation(tip+self.settings.travel_lift*up, up, tangent, q, self.settings)
            if lifted is None:
                return None
            waypoints.append(lifted.pose.q)
        route = [*waypoints, destination]
        if all(sweep(a, b).clear for a, b in zip([self.q, *waypoints], route)):
            return route
        return None

    @timed('arrival.route_search')
    def _travel_routes(self, destination, point, normal):
        start = self.q.copy()
        contact = np.array([self.current_point, point])
        sweeps={}
        def sweep(a,b):
            self.audit.checkpoint()
            key=(np.asarray(a).tobytes(),np.asarray(b).tobytes())
            if key not in sweeps:sweeps[key]=self.world.sweep(a,b,contact,travel=True)
            return sweeps[key]
        def fixed_route(a,b,fixed):
            # A long fixed-TCP rotary recipe can have dozens of waypoint
            # sweeps. Reserve the travel allowance so a slow promising recipe
            # cannot starve lifted withdrawal and remote-parking alternatives.
            try:
                with self.audit.optional_search_deadline(min(1.5,max(.5,self.settings.segment_time_limit*.05))):
                    return self._fixed_tcp_rotary_route(a,b,fixed,sweep)
            except PlanningError as exc:
                if exc.code!='SEGMENT_TIME_LIMIT':raise
                self.audit.checkpoint()
                return None
        if sweep(start,destination).clear:
            return [destination]
        # Direct, lifted, and fully parked reorientation are independent route
        # candidates. Every segment of every selected route is swept.
        routes = [];departures=[start];arrivals=[destination]
        p0, p1 = self.kinematics.forward(start), self.kinematics.forward(destination)
        if not self.world.check_pose(p1, point).clear:
            return None
        if self.kinematics.wrist_sequence and not getattr(self, '_arrival_quick_route', False):
            fixed0=transform_points(np.linalg.inv(p0.frames[self.machine.bed]),p0.tip)
            fixed1=transform_points(np.linalg.inv(p1.frames[self.machine.bed]),p1.tip)
            if np.linalg.norm(fixed1-fixed0)<=1e-8:
                route=fixed_route(start,destination,fixed0)
                if route is not None:return route
            else:
                # A branch arrival may need rotation BEFORE translation (or
                # after it). Project the intermediate carriage onto the actual
                # fixed-TCP manifold, rather than interpolating XYZ blindly.
                for rotate_first in (True,False):
                    stage=(destination if rotate_first else start).copy()
                    point_at_stage=fixed0 if rotate_first else fixed1
                    pose=self.kinematics.forward(stage)
                    stage[:3]=transform_points(pose.frames[self.machine.bed],point_at_stage)-pose.frames[self.machine.tool][:3,:3]@np.asarray(self.machine.tcp)
                    if np.any(stage<self.kinematics.minimum) or np.any(stage>self.kinematics.maximum):continue
                    if not self.world.check_pose(self.kinematics.forward(stage),point_at_stage).clear:continue
                    translation=(stage,destination) if rotate_first else (start,stage)
                    if not sweep(*translation).clear:continue
                    a,b=(start,stage) if rotate_first else (stage,destination)
                    rotation=fixed_route(a,b,point_at_stage)
                    if rotation is not None:
                        return [*rotation,destination] if rotate_first else [stage,*rotation]
        lifted = self._held_lift(destination, sweep)
        if lifted is not None:
            return lifted
        if getattr(self, '_arrival_quick_route', False):
            return None
        from .routing import affine_transit, affine_remote_park
        # Major posture changes near a printed part need a real withdrawal,
        # then reorientation in remote space. A short local lift is not a
        # certificate that an upright arrival is impossible.
        if (not self.kinematics.wrist_sequence and not self.kinematics.analytic_cartesian
                and np.any(np.abs(destination-start)[self.kinematics.rotary] > 20.)):
            try:
                with self.audit.optional_search_deadline(4.):
                    route=affine_remote_park(self,start,destination,sweep)
            except PlanningError as exc:
                if exc.code != 'SEGMENT_TIME_LIMIT':raise
                self.audit.checkpoint();route=None
            if route is not None:return route
        try:
            with self.audit.optional_search_deadline(3.):
                route = affine_transit(self, start, destination, sweep)
        except PlanningError as exc:
            if exc.code != 'SEGMENT_TIME_LIMIT':
                raise
            self.audit.checkpoint()
            route = None
        if route is not None:
            return route
        if self.settings.instruction_shortcut_version>=5 and self.kinematics.wrist_sequence:
            # Reorienting beside a tall printed core can require lateral
            # withdrawal; lifting along either up direction can move INTO it.
            part0=transform_points(np.linalg.inv(p0.frames[self.machine.bed]),p0.tip)
            radial=(part0+point)*.5-self.document.mesh.bounds.mean(axis=0)
            directions=[*np.eye(3),*-np.eye(3)]
            if np.linalg.norm(radial)>1e-8:directions.insert(0,unit(radial))
            for distance in (self.settings.travel_lift,max(6.,self.settings.travel_lift*2),max(12.,self.settings.travel_lift*4)):
                for direction in directions:
                    moved=[]
                    for pose,base in ((p0,part0),(p1,point)):
                        state=pose.q.copy()
                        state[:3]=transform_points(pose.frames[self.machine.bed],base+direction*distance)-pose.frames[self.machine.tool][:3,:3]@np.asarray(self.machine.tcp)
                        valid=not (np.any(state<self.kinematics.minimum) or np.any(state>self.kinematics.maximum))
                        moved.append(state if valid else None)
                    if moved[0] is not None:departures.append(moved[0])
                    if moved[1] is not None:arrivals.append(moved[1])
                    if all(q is not None for q in moved):routes.append([*moved,destination])
        for lift in (self.settings.travel_lift, max(self.settings.travel_lift*3, 12)):
            bed_up0 = p0.frames[self.machine.bed][:3, 2]
            bed_up1 = p1.frames[self.machine.bed][:3, 2]
            for direction0, direction1 in ((p0.up, p1.up), (bed_up0, bed_up1)):
                raised0 = self._world_pose(p0.tip+direction0*lift, p0.up, start)
                raised1 = self._world_pose(p1.tip+direction1*lift, p1.up, destination)
                if raised0 is not None:departures.append(raised0)
                if raised1 is not None:arrivals.append(raised1)
                if raised0 is not None and raised1 is not None:
                    routes.append([raised0, raised1, destination])
        radius = float(np.linalg.norm(self.document.mesh.vertices, axis=1).max())
        bed_radius=float(np.linalg.norm(self.world.meshes[self.machine.bed].vertices,axis=1).max()) if self.machine.bed in self.world.meshes else radius
        body_reach=max((float(np.linalg.norm(mesh.vertices-np.asarray(self.machine.tcp),axis=1).max())
                        for name,mesh in self.world.meshes.items() if name!=self.machine.bed),default=40.)
        parks=[np.array([0.,0.,radius+45+self.settings.travel_lift]),
               np.array([0.,0.,max(radius,bed_radius)+body_reach+self.machine.clearance+self.settings.travel_lift])]
        lifted0 = self._world_pose(p0.tip+p0.up*self.settings.travel_lift, p0.up, start)
        lifted1 = self._world_pose(p1.tip+p1.up*self.settings.travel_lift, p1.up, destination)
        for park in parks:
            parked0=self._world_pose(park,[0.,0.,1.],start)
            parked1=self._world_pose(park,[0.,0.,1.],destination)
            if not all(q is not None for q in (parked0,parked1,lifted0,lifted1)):continue
            routes.append([lifted0,parked0,parked1,lifted1,destination])
            if self.kinematics.analytic_cartesian or self.kinematics.wrist_sequence:
                # Explicit noncommuting rotary sequences at a checked retract
                # station. Every intermediate leg still receives its sweep.
                import itertools
                for bed_order in itertools.permutations((3,4,5)):
                    for head_first in (False,True):
                        state=parked0.copy();sequence=[]
                        groups=([*range(6,len(state))],list(bed_order)) if head_first else (list(bed_order),[*range(6,len(state))])
                        for group in groups:
                            for axis in group:
                                if abs(state[axis]-parked1[axis])<=1e-8:continue
                                state=state.copy();state[axis]=parked1[axis]
                                sequence.append(state)
                        if sequence:routes.append([lifted0,parked0,*sequence,parked1,lifted1,destination])
        def cost(route):
            prior, total = start, 0.0
            for q in route:
                total += self.kinematics.time_score(prior, q)
                prior = q
            return total
        for route in sorted(routes, key=cost):
            previous = start
            valid = True
            for q in route:
                if not sweep(previous,q).clear:
                    valid = False
                    break
                previous = q
            if valid:
                return route
        if self.kinematics.wrist_sequence:
            # Withdrawal and approach are independent sides of a route. A
            # lateral escape may require remote parking before reorientation;
            # no identical direction on both sides is physically necessary.
            # All cached sweeps are exact ordered endpoints in this ONE
            # immutable-material routing call, never cross-call acceptance.
            def unique(states):
                result=[];seen=set()
                for state in states:
                    key=state.tobytes()
                    if key not in seen:seen.add(key);result.append(state)
                return result
            departures=unique(departures);arrivals=unique(arrivals)
            def depart(park):
                options=sorted(departures,key=lambda q:self.kinematics.time_score(start,q)+self.kinematics.time_score(q,park))
                for q in options:
                    if sweep(start,q).clear and sweep(q,park).clear:return [q,park]
                return None
            def arrive(park):
                options=sorted(arrivals,key=lambda q:self.kinematics.time_score(park,q)+self.kinematics.time_score(q,destination))
                for q in options:
                    if sweep(park,q).clear and sweep(q,destination).clear:return [q,destination]
                return None
            choices=[]
            for park in parks:
                a=self._world_pose(park,p0.up,start);b=self._world_pose(park,p1.up,destination)
                if a is None or b is None:continue
                leaving=depart(a)
                if leaving is None:continue
                approaching=arrive(b)
                if approaching is None:continue
                middles=[[b]]
                import itertools
                for bed_order in itertools.permutations((3,4,5)):
                    for head_first in (False,True):
                        state=a.copy();middle=[]
                        groups=([*range(6,len(state))],list(bed_order)) if head_first else (list(bed_order),[*range(6,len(state))])
                        for group in groups:
                            for axis in group:
                                if abs(state[axis]-b[axis])<=1e-8:continue
                                state=state.copy();state[axis]=b[axis];middle.append(state)
                        middles.append([*middle,b])
                for middle in sorted(middles,key=lambda states:cost([*leaving,*states,*approaching])):
                    previous=a;clear=True
                    for state in middle:
                        if not sweep(previous,state).clear:clear=False;break
                        previous=state
                    if not clear:continue
                    route=[];previous=start
                    for state in [*leaving,*middle,*approaching]:
                        if not np.array_equal(previous,state):route.append(state)
                        previous=state
                    choices.append(route);break
            if choices:
                route=min(choices,key=cost)
                self.audit.emit('staged_withdrawal_route','Combined checked withdrawal, remote reorientation and independent approach',
                    level='DEBUG',data={'legs':len(route),'tested_unique_sweeps':len(sweeps)})
                return route
        return find_route(self.kinematics, self.world, start, destination, contact, self.settings.route_samples, self.audit)

    @timed('arrival.travel')
    def travel_to(self, point, normal, tangent, rotary, lookahead=None, *, local_retry=False):
        # A contour begins a new instruction set: compare all configured seeds
        # before choosing its pose. Continuation within a contour warm-starts
        # locally and broadens on failure to preserve joint continuity.
        from .quality import ideal_geometry
        contact = np.array([self.current_point, point])

        def clear_endpoint(candidate):
            pose = candidate.pose
            result = self.world.check_pose(pose, self.world.travel_contact(pose, contact))
            if not result.clear:
                search.failure_reasons.add('ARRIVAL_ENDPOINT_COLLISION', pair=result.pair, reason=result.reason)
                self.audit.emit('arrival_endpoint_rejected',
                                'Rejected a colliding endpoint before arrival lookahead',
                                level='DEBUG', data={'pair': result.pair, 'reason': result.reason})
            return result.clear

        def follows_contour(candidate):
            if not lookahead:
                return True
            future_q = candidate.pose.q
            for p, n, t in lookahead:
                futures = self.kinematics.solve(p, n, t, future_q, self.settings, self.audit, rotary=True)
                if not futures:
                    search.failure_reasons.add('ARRIVAL_WINDING_LIMIT')
                    self.audit.emit("lookahead", "Arrival winding rejected: upcoming contour would exceed joint limits",
                                    level="DEBUG", data={"q": candidate.pose.q})
                    return False
                future_q = futures[0].pose.q
            return True

        from .routing import ArrivalSearch
        search = ArrivalSearch(self, point, normal)

        generic = not (self.kinematics.wrist_sequence or self.kinematics.analytic_cartesian)
        # The whole normal winding, not a single endpoint, selects the
        # physical spindle. A failed optional arrival leaves ordinary routes.
        winding=getattr(self,'_annular_arrival_path',None)
        if generic and winding is not None and not local_retry:
            from .annular_motion import spindle_seeds
            selected_spindle=None
            try:
                with self.audit.optional_search_deadline(min(8., self.settings.arrival_time_limit*.25)):
                    for candidate,axis,delta in spindle_seeds(self.kinematics,winding[0],winding[1],self.q,self.settings,self.audit,rotary=rotary,tangent=tangent,axis_hint=winding[2] if len(winding)>2 else None):
                        if not clear_endpoint(candidate):continue
                        route=search.quick(candidate,'rotary')
                        if route is not None:
                            selected_spindle=(candidate,axis,delta,route)
                            break
            except PlanningError as exc:
                if exc.code!='SEGMENT_TIME_LIMIT':raise
                self.audit.checkpoint()
                self.audit.emit('annular_spindle_declined','Optional spindle arrival budget expired; retaining ordinary arrival candidates',level='DEBUG')
            if selected_spindle is not None:
                candidate,axis,delta,route=selected_spindle
                self._commit_arrival(candidate,route,normal)
                self._target_start_normal=np.asarray(normal).copy()
                self._annular_spindle_axis=axis
                self.audit.emit('annular_spindle_arrival','Selected a checked upright arrival with full contour winding room',data={'axis':self.kinematics.machine.axes[axis].name,'winding_joint_units':float(np.ptp(delta))})
                return 'rotary' if rotary else 'conventional'
        if rotary and getattr(self, '_prefer_bed_yaw', False):
            from .rotary_heading import arrival_candidates, follows_sampled_heading
            candidates = list(arrival_candidates(self.kinematics,point,normal,tangent,self.q,self.settings))
            for candidate in candidates:
                if (clear_endpoint(candidate) and follows_sampled_heading(self.kinematics,candidate,lookahead,self.settings)):
                    route=search.quick(candidate,'rotary')
                    if route is not None:
                        self._commit_arrival(candidate,route,normal)
                        self._target_start_normal=np.asarray(normal).copy()
                        return 'rotary'
        if generic:
            # All orientations are held under this topology-derived affine
            # translation. Try a direct arrival at the geometric lower bound
            # before paying for distant numerical seeds on every raster row.
            held = self.kinematics.generic_ik.affine_continuation(
                point, normal, tangent, self.q, self.settings, rotary=rotary)
            if (held is not None and ideal_geometry(held) and held.orientation_error <= 1e-5
                    and clear_endpoint(held) and follows_contour(held)):
                def sweep(a, b):
                    return self.world.sweep(a, b, contact, travel=True)
                route = ([held.pose.q] if sweep(self.q, held.pose.q).clear
                         else self._held_lift(held.pose.q, sweep))
                if route is not None:
                    self._commit_arrival(held, route, normal)
                    self._target_start_normal = np.asarray(normal).copy()
                    return "rotary" if rotary else "conventional"
        if generic:
            # Try topology-derived upright endpoint families before the costly
            # multistart search. A failed local seed is not infeasibility.
            # Free-heading coherence is appropriate only for automatic,
            # locally constant-normal contour runs. Explicit curved intent
            # retains the original constrained search priority.
            from .contours import local_intent
            coherent = (rotary and self.settings.allow_planar_fallback and lookahead
                        and self._curve is None
                        and local_intent(point, self.settings) == 'auto'
                        and all(local_intent(p, self.settings) == 'auto' and
                                np.linalg.norm(n-normal) <= 1e-8 for p,n,_ in lookahead))
            modes = (True, False) if coherent else (rotary,)
            seen_upright = set()
            for constrained in modes:
                # A varying field is not a reason to omit an independent
                # upright bed seed. The previous posture is only one local
                # orientation basin. Keep the other checked route families.
                for upright in self.kinematics.generic_ik.upright_arrival_candidates(
                        point, normal, tangent, self.q, self.settings, self.audit, rotary=constrained):
                    if coherent and upright.orientation_error > 1e-5:continue
                    key = upright.pose.q.tobytes()
                    if key in seen_upright: continue
                    seen_upright.add(key)
                    if not clear_endpoint(upright) or (constrained and not follows_contour(upright)):
                        continue
                    selected = 'rotary' if constrained else 'planar_fallback' if rotary else 'conventional'
                    route = search.quick(upright, selected)
                    if route is not None:
                        self._commit_arrival(upright, route, normal)
                        self._target_start_normal = np.asarray(normal).copy()
                        return selected
            if local_retry and self.settings.fast_slicing:
                n = unit(normal)
                tangent_in_plane = tangent-n*np.dot(n, tangent)
                if np.linalg.norm(tangent_in_plane) > 1e-10:
                    local = self.kinematics.generic_ik.rotary_orientation_continuation(
                        point, n, unit(tangent_in_plane), self.q, self.settings, rotary=rotary)
                    if (local is not None and clear_endpoint(local) and follows_contour(local)):
                        route = search.quick(local, "rotary" if rotary else "conventional")
                        if route is not None:
                            self._commit_arrival(local, route, normal)
                            self._target_start_normal = np.asarray(normal).copy()
                            return "rotary" if rotary else "conventional"
        if local_retry and np.linalg.norm(np.asarray(point)-self.current_point) <= self.settings.position_tolerance:
            # Reacquiring a tangent at an existing deposition seam is optional:
            # a new full multistart arrival at the same point can dominate the
            # cost of every curved contour. Try the local constrained family,
            # then let the ordinary next-edge deposition planner independently
            # test rotary motion (including its normal alignment and fallback).
            for candidate in self._candidates(point, normal, tangent, rotary, broad=False, expand=False):
                if not clear_endpoint(candidate) or not follows_contour(candidate):
                    continue
                route = search.quick(candidate, "rotary" if rotary else "conventional")
                if route is not None:
                    self._commit_arrival(candidate, route, normal)
                    self._target_start_normal = np.asarray(normal).copy()
                    return "rotary" if rotary else "conventional"
            raise PlanningError("NO_ARRIVAL_ROUTE", "Local tangent reacquisition did not find a quick checked route; deposition will try the next edge", local_retry=True)
        from .normal_clearance import bed_arm_normal_obstruction
        blocked=bed_arm_normal_obstruction(self.kinematics,self.world,point,normal,self.settings.orientation_tolerance)
        mode = "rotary" if rotary else "conventional"
        from .normal_clearance import rigid_tool_normal_obstruction
        generic_blocked = generic and getattr(self,'_verify_prefix',None) is None and rigid_tool_normal_obstruction(self.kinematics,self.world,point,normal,self.settings.orientation_tolerance)
        if (not blocked and not generic_blocked and generic and self.settings.fast_slicing
                and self.kinematics.generic_ik.affine_translation_axes):
            from .search_frontier import prioritized_affine_frontier
            proposals=self.kinematics.affine_seed_candidates(point,normal,tangent,self.q,self.settings,self.audit,rotary)
            for candidate in prioritized_affine_frontier(proposals,self.audit,seconds=.5,lower_bound_only=True):
                if clear_endpoint(candidate) and follows_contour(candidate):
                    route=search.quick(candidate,mode)
                    if route is not None:
                        self._commit_arrival(candidate,route,normal)
                        self._target_start_normal=np.asarray(normal).copy()
                        self.plan.stats['lazy_arrival_seed_accepts']=self.plan.stats.get('lazy_arrival_seed_accepts',0)+1
                        return mode
        candidates = [] if blocked else self._candidates(point, normal, tangent, rotary, broad=True)
        def arrival_groups():
            if blocked:
                self.audit.emit('normal_cone_obstruction','Proved bed/arm overlap throughout the ordinary normal cone',level='DEBUG',data=blocked)
                from .quality import normal_quality_limit
                limit=normal_quality_limit(self.settings)
                cap_blocked=bed_arm_normal_obstruction(self.kinematics,self.world,point,normal,limit)
                if cap_blocked:
                    self.audit.emit('quality_cone_obstruction','Proved bed/arm overlap throughout the permitted quality cone',level='DEBUG',data=cap_blocked)
                    return
                for c,selected in self._preferred_clearance_candidates(point,normal,tangent,rotary,'quality_fallback'):
                    yield [c],selected
                yield from self._normal_clearance_groups(point,normal,tangent,
                    rotary and not self.settings.allow_planar_fallback,'quality_fallback',
                    limit=limit,minimum=self.settings.orientation_tolerance)
                if rotary and self.settings.allow_planar_fallback:
                    yield from self._normal_clearance_groups(point,normal,tangent,True,'quality_fallback',
                        limit=limit,minimum=self.settings.orientation_tolerance)
                return
            yield [c for c in candidates if ideal_geometry(c)],mode
            available=[(c,mode) for c in candidates if not ideal_geometry(c)]
            if rotary and self.settings.allow_planar_fallback:
                free=self._candidates(point,normal,tangent,False,broad=True)
                yield [c for c in free if ideal_geometry(c)],'planar_fallback'
                available.extend((c,'planar_fallback') for c in free if not ideal_geometry(c))
            for c,selected in self._preferred_clearance_candidates(point,normal,tangent,rotary,mode):
                yield [c],selected
            if (generic and generic_blocked and self._path_support is not None
                    and not local_retry and self.kinematics.generic_ik.affine_translation_axes):
                # A proved nominal obstruction says nothing about adjusted
                # normals. Try upright clearance rings before expensive generic
                # IK. Collect clear endpoints within an advisory allowance;
                # route search and actual deposition remain independent.
                from .path_arrival import upright_clearance_arrivals
                adjusted=[]
                constrained=rotary and not self.settings.allow_planar_fallback
                try:
                    with self.audit.optional_search_deadline(4.):
                        for c in upright_clearance_arrivals(self,point,normal,tangent,constrained):
                            if not clear_endpoint(c):continue
                            adjusted.append(c)
                            if len(adjusted)>=6:break
                except PlanningError as exc:
                    if exc.code!='SEGMENT_TIME_LIMIT':raise
                    self.audit.checkpoint()
                if adjusted:
                    self.audit.emit('upright_clearance_arrival_candidates',
                                    'Found collision-checked upright off-normal arrival endpoints',
                                    level='DEBUG',data={'count':len(adjusted)})
                    yield adjusted,'planar_fallback' if rotary and not constrained else 'quality_fallback'
            for c,selected in sorted(available,key=lambda item:item[0].score):yield [c],selected
            if self.kinematics.wrist_sequence:
                yield from self._normal_clearance_groups(point,normal,tangent,rotary,mode)
                if rotary and self.settings.allow_planar_fallback:
                    yield from self._normal_clearance_groups(point,normal,tangent,False,'planar_fallback')
            elif generic and self._path_support is not None and self.settings.fast_slicing:
                # Once nominal proposals have failed their physical checks,
                # test nearby approach aliases before consuming the larger
                # reoptimizing numerical search. Build proposals within the
                # optional budget, then check their complete routes normally.
                from itertools import islice
                from .deposition_routes import target_candidates
                nearby = []
                try:
                    with self.audit.optional_search_deadline(2.):
                        nearby_groups = target_candidates(
                            self, point, normal, tangent,
                            rotary and not self.settings.allow_planar_fallback,
                            deposition=False, nearby=True)
                        for candidate in islice(nearby_groups, 4):
                            nearby.append(candidate)
                except PlanningError as exc:
                    if exc.code != 'SEGMENT_TIME_LIMIT':
                        raise
                    self.audit.checkpoint()
                yield from nearby
            yield self._optional_numerical_candidates(point,normal,tangent,rotary),mode
            if generic and rotary and self.settings.fast_slicing and self.settings.allow_planar_fallback:
                yield self._optional_numerical_candidates(point,normal,tangent,False),'planar_fallback'
            if self.kinematics.wrist_sequence:
                from .quality import normal_quality_limit
                limit=normal_quality_limit(self.settings)
                constrained=rotary and not self.settings.allow_planar_fallback
                held=None
                if (self._path_support is not None and not local_retry
                        and (not rotary or self.settings.allow_planar_fallback)):
                    from .path_arrival import held_arrival_candidate
                    proposal=held_arrival_candidate(self.kinematics,point,normal,self.q,self.settings)
                    if proposal is not None and proposal.orientation_error<=limit+1e-7:
                        held=proposal
                if held is None:
                    yield from self._normal_clearance_groups(point,normal,tangent,constrained,'quality_fallback',
                                                             limit=limit,minimum=self.settings.orientation_tolerance)
                else:
                    # Keep the accepted current posture in normal-quality order:
                    # lower-angle clearance rings are still tried first, then the
                    # held posture, then the remaining larger-angle rings. Bound
                    # the lower-ring slice so a deep ring scan cannot exhaust
                    # the arrival deadline before the already clear held pose.
                    def lower_clearance_rings():
                        rings=self._normal_clearance_groups(
                            point,normal,tangent,constrained,'quality_fallback',
                            limit=limit,minimum=self.settings.orientation_tolerance,
                            maximum=held.orientation_error)
                        until=time.monotonic()+max(2., float(self.settings.arrival_time_limit)*.25)
                        while True:
                            remaining=until-time.monotonic()
                            if remaining<=0.:return
                            try:
                                # Keep the optional slice active only while
                                # generating the next ring, never while the
                                # caller quick-checks its candidates.
                                with self.audit.optional_search_deadline(remaining):
                                    group=next(rings)
                            except StopIteration:
                                return
                            except PlanningError as exc:
                                if exc.code!='SEGMENT_TIME_LIMIT':raise
                                self.audit.checkpoint()
                                return
                            yield group
                    yield from lower_clearance_rings()
                    yield [held],'quality_fallback'
                    yield from self._normal_clearance_groups(point,normal,tangent,constrained,'quality_fallback',
                                                             limit=limit,minimum=self.settings.orientation_tolerance,
                                                             above=held.orientation_error)
                if rotary and self.settings.allow_planar_fallback:
                    # Permitting a free-heading fallback must not drop the
                    # tangent-constrained full normal cone. A narrow arm/body
                    # clearance window can exist only for tangent-aligned roll.
                    yield from self._normal_clearance_groups(point,normal,tangent,True,'quality_fallback',
                                                             limit=limit,minimum=self.settings.orientation_tolerance)
            elif self._path_support is not None:
                # A stand-alone request for a particular approach orientation
                # must still report unreachable IK. Only a deposition path
                # owns the subsequent material and motion validation.
                from .deposition_routes import target_candidates
                yield from target_candidates(self, point, normal, tangent, rotary and not self.settings.allow_planar_fallback,
                                             deposition=False)
        any_pose = bool(candidates) or blocked is not None
        def fair_arrivals():
            seen=set();deferred=[]
            for options,selected_mode in arrival_groups():
                primary=[]
                for candidate in options:
                    if not ideal_geometry(candidate) and deferred:
                        yield from deferred;deferred=[]
                    key=candidate.endpoint_key
                    # Only proven wrist canonical rigid matrices identify a
                    # family. Retain every winding for a later routing attempt;
                    # an exhausted bounded RRT is never a nonexistence proof.
                    if (isinstance(key,tuple) and len(key)==3 and
                            all(isinstance(v,bytes) and len(v)==72 for v in key[:2])):
                        family=key
                        if family in seen:
                            deferred.append(([candidate],selected_mode));continue
                        seen.add(family)
                    primary.append(candidate)
                if primary:yield primary,selected_mode
            yield from deferred
        def accept(candidate, route, selected_mode):
            # Do not mistake a quick route to a worse pose for a proof that a
            # queued upright endpoint is unreachable. Spend a bounded deeper
            # search on the preferred family before committing the fallback.
            if ((generic or self.kinematics.wrist_sequence) and not local_retry
                    and not ideal_geometry(candidate)):
                preferred=search.prefer_ideal_before(candidate)
                if preferred is not None:
                    candidate,route,selected_mode=preferred
                # Nominal-normal alignment may be blocked by deposited material.
                # Before accepting a tilted adjusted tool, re-express its
                # already reachable relative frame with the bed instead.
                if generic and not ideal_geometry(candidate):
                    from .upright_reframe import upright_equivalents
                    try:
                        with self.audit.optional_search_deadline(3.):
                            for alternative in upright_equivalents(self.kinematics,point,candidate.pose,
                                    normal,tangent,self.q,self.settings,self.audit,rotary=selected_mode=='rotary'):
                                if not clear_endpoint(alternative):continue
                                if selected_mode=='rotary' and not follows_contour(alternative):continue
                                alternative_route=search.quick(alternative,selected_mode)
                                if alternative_route is not None:
                                    candidate,route=alternative,alternative_route
                                    self.audit.emit('upright_relative_arrival','Validated upright travel preserving an adjusted relative tool frame',data={'point':point,'joints':candidate.pose.q,'normal_error_degrees':candidate.orientation_error})
                                    break
                    except PlanningError as exc:
                        if exc.code!='SEGMENT_TIME_LIMIT':raise
                        self.audit.checkpoint()
            self._commit_arrival(candidate, route, normal)
            if selected_mode == "planar_fallback":
                self.audit.emit('arrival_heading_fallback',
                    'Used a checked free-heading travel; upcoming deposition will independently test rotary motion',
                    level='WARNING', data={'rotary_requested': bool(rotary),
                    'decision_scope': 'this non-extruding travel only',
                    'subsequent_deposition_requires_checks': True})
            self._target_start_normal = np.asarray(normal).copy()
            return selected_mode

        families_checked = 0
        deep_window_end = time.monotonic() + max(2., float(self.settings.arrival_time_limit)*.25)
        for options, selected_mode in fair_arrivals():
            any_pose |= bool(options)
            for candidate in options:
                if not clear_endpoint(candidate):
                    continue
                if selected_mode == "rotary" and not follows_contour(candidate):
                    continue
                route = search.quick(candidate, selected_mode)
                if route is not None:
                    return accept(candidate, route, selected_mode)
            # An entire cheap endpoint family gets a chance before any one
            # destination can consume the full arrival deadline. Try one
            # bounded deeper route, then continue to the next pose family.
            # Earlier ideal route probes must not exhaust the parent arrival
            # budget before smaller-error held or normal-clearance families
            # are reached; keep a quarter for those cheaper checks and leave
            # remaining pending routes to the ordinary final deep search.
            families_checked += 1
            if (families_checked >= 2 and not local_retry
                    and time.monotonic() < deep_window_end):
                result = search.deep_next()
                if result is not None:
                    return accept(*result)
        # An already accepted posture is a useful free-heading travel
        # proposal even when it cannot match this contour's nominal normal.
        # Try it only after the ordinary endpoint families; do not make a
        # nonideal posture outrank a previously accepted better route.
        if (generic and self._path_support is not None and not local_retry
                and (not rotary or self.settings.allow_planar_fallback)):
            from .path_arrival import held_arrival_candidate
            held = held_arrival_candidate(self.kinematics, point, normal, self.q, self.settings)
            if held is not None:
                any_pose = True
                if clear_endpoint(held):
                    selected = 'planar_fallback' if rotary else 'quality_fallback'
                    route = search.quick(held, selected)
                    if route is not None:
                        self.audit.emit('held_arrival_recovery',
                            'Validated travel with the previous tool posture; deposition is checked independently',
                            data={'orientation_error_deg':held.orientation_error})
                        return accept(held, route, selected)
        # Revisit remaining endpoints with the original complete route
        # machinery, using fair finite slices of the remaining parent budget.
        while search.pending or search.retry_timed_out():
            result = search.deep_next(final=True)
            if result is not None:
                return accept(*result)
        self.audit.checkpoint()
        if not any_pose:
            raise PlanningError("BUILD_DIRECTION_UNREACHABLE", "No candidate pose realized the requested build direction in the configured search.",
                                point=point, normal=normal, axes=[a.model_dump() for a in self.machine.axes], causes=search.failure_reasons.records())
        raise PlanningError("NO_ARRIVAL_ROUTE", "No reachable, collision-free arrival route found within configured search limits", point=point, normal=normal, candidates=len(candidates), chunk=self._context["chunk"], causes=search.failure_reasons.records())

    def _commit_arrival(self, candidate, route, normal):
        self.audit.checkpoint()
        self._retract()
        for q in route:
            pose = self.kinematics.forward(q)
            part = transform_points(np.linalg.inv(pose.frames[self.machine.bed]), pose.tip)
            moving_rotation = np.any(np.abs(q-self.q)[self.kinematics.rotary] > 1e-3)
            length = np.linalg.norm(part-self.current_point)
            decision = self._selection_math(candidate) if self.settings.instruction_math else None
            self._append(q, part, normal, "transform" if moving_rotation else "travel", "transition",
                         seconds=length/self.settings.travel_speed, decision=decision)
        self._retract(undo=True)

    def _fallback(self, reason):
        # Fallback is not an irrecoverable judgment about an entire contour.
        # Preserve this local decision, then permit a bounded retry when the
        # source tangent has materially rotated; any retry must pass the
        # normal IK, sweep and bead-support gates before extrusion.
        if not self._contour_fallback:
            self._fallback_anchor = self.current_point.copy()
            self._fallback_tangent = (None if self._last_source_tangent is None else
                                      self._last_source_tangent.copy())
        self._contour_fallback = True
        self.fallback_count += 1
        key = (self._context["chunk"], self._context["layer"], reason)
        if key not in self._fallback_reported:
            self._fallback_reported.add(key)
            self.audit.emit("fallback", reason, level="WARNING", data={"bounded_search": True, "seeds": self.settings.ik_seeds, "intent": "rotary preferred; conventional selected after tested rotary routes failed"})

    def print_segment(self, point, normal, tangent, rotary, extrusion, depth=0, *, checked_endpoint=None, coherent_endpoint=None):
        if getattr(self.settings,'segment_position_tolerance_factor',0.) and not getattr(self,'_in_edge_recovery',False):
            from .deposition_recovery import try_scaled_segment
            if try_scaled_segment(self,point,normal,tangent,rotary,extrusion,depth):return
        if (checked_endpoint is None and coherent_endpoint is None and not getattr(self,'_in_edge_recovery',False)):
            from .deposition_recovery import try_upright_segment
            if try_upright_segment(self,point,normal,tangent,rotary,extrusion,depth):return
        self.audit.set_state("pending_segment", {"point": point, "normal": normal, "tangent": tangent, "rotary": rotary, "extrusion": extrusion, "joints": self.q, "from": self.current_point, "context": self._context, "instruction_count": len(self.plan.instructions),
            "search_state": {"field_active":self._field_active,"contour_fallback":self._contour_fallback,
                             "retracted":self._retracted,"layer_thickness":self._layer_thickness,
                             "target_start_normal":self._target_start_normal,"curve":self._curve,
                             "height_profile":getattr(self,'_height_profile',None),
                             "supported_path":None if self._supported_path is None else asdict(self._supported_path),
                             "support_prefix_beads":self.deposition_support._bead_limit,
                             "support_beads":len(self.support.beads),"material_spheres":len(self.world.centers),
                             "material_geometry_spheres":self.world.material_geometry_sphere_count,
                             "material_geometry_registered":self.world.has_material_geometry()}})
        self.audit.emit("segment_begin", "Planning source segment", level="DEBUG", data={"point": point, "normal": normal, "tangent": tangent, "rotary_requested": rotary, "work_limit": self.settings.segment_work_limit, "time_limit": self.settings.segment_time_limit})
        self._last_source_tangent = np.asarray(tangent, dtype=float).copy()
        # Keep source heading intent distinct from the effective fallback mode:
        # a field-normal-only stroke has a free heading, whereas a turning wall
        # cannot regain its rotary label by matching only the build normal.
        self._source_heading_required = bool(rotary)
        budget = {"remaining": self.settings.segment_work_limit}
        if checked_endpoint is not None:
            budget['preferred_endpoint'] = checked_endpoint
        if coherent_endpoint is not None:
            budget['coherent_endpoint'] = coherent_endpoint
        with self.audit.deadline(self.settings.segment_time_limit, point=point, normal=normal, chunk=self._context["chunk"], layer=self._context["layer"], work_limit=self.settings.segment_work_limit):
            prefix = len(self.plan.instructions)
            try:
                return self._print_segment(point, normal, tangent, rotary, extrusion, depth, budget)
            except PlanningError as exc:
                if exc.code in ('SEGMENT_TIME_LIMIT', 'SEGMENT_WORK_LIMIT'):
                    # A rejected candidate is evidence about that specific
                    # motion only. Keep the bounded stop as the primary code.
                    if 'last_support_rejection' in budget:
                        exc.details.setdefault('last_support_rejection', budget['last_support_rejection'])
                    raise
                if exc.code != 'NO_DEPOSITION_ROUTE':
                    raise
                # A recursive child's diagnostics do not include alternatives
                # rejected at the original target before splitting.
                if exc.details.get('depth', 0) > depth:
                    root = (self.current_point.tobytes(), np.asarray(point).tobytes())
                    counts = budget.get('edge_failure_reasons', {}).get(root)
                    if counts and counts.records():
                        exc.details['causes'] = [*exc.details.get('causes', ()),
                            dict(code='SOURCE_EDGE_REJECTIONS', point=point, causes=counts.records())]
                if (not depth and not rotary and checked_endpoint is None and coherent_endpoint is None
                        and len(self.plan.instructions) == prefix and budget.get('collision_edges')):
                    from .coherent_wall import try_collision_seam
                    if try_collision_seam(self, point, normal, tangent, extrusion):
                        return
                raise

    def _motion_sample_count(self, q, point, start_q, start_point):
        delta = np.abs(q-start_q)
        resolution = np.where(self.kinematics.rotary, min(2., self.settings.collision_step_deg), self.support.spacing)
        length = np.linalg.norm(np.asarray(point)-start_point)
        count = max(5, int(np.ceil(np.max(delta/resolution)))+1, int(np.ceil(length/self.support.spacing))+1)
        if count > 4096:
            raise PlanningError('MOTION_SAMPLE_LIMIT', 'A deposition move exceeds the motion-sampling budget.', samples=count)
        return count

    @timed('kinematics.motion_trace')
    def _motion_trace(self, q, point, start_q=None, start_point=None):
        start_q = self.q if start_q is None else start_q
        start_point = self.current_point if start_point is None else start_point
        count = self._motion_sample_count(q, point, start_q, start_point)
        fractions = np.linspace(0, 1, count)
        delta = q-start_q
        if count <= 64:
            self.audit.checkpoint()
            return self.kinematics.part_poses(start_q+delta*fractions[:,None])
        points = np.empty((count, 3))
        normals = np.empty_like(points)
        for i in range(0, count, 64):
            self.audit.checkpoint()
            interval = slice(i, i+64)
            points[interval], normals[interval] = self.kinematics.part_poses(
                start_q+delta*fractions[interval, None])
        return points, normals

    def _affine_deposition(self,q):
        changed = np.flatnonzero(self.q != q)
        return all(i in self.kinematics.generic_ik.affine_translation_axes for i in changed)

    def _deposit_trace(self, points, normals, thickness, width, affine=False):
        geometry_complete=(self.world.material_geometry is self.support and self.world.has_material_geometry())
        edges=np.diff(points,axis=0);lengths=np.linalg.norm(edges,axis=1)
        valid=lengths>PATH_POSITION_EPSILON
        # A certified affine command is a single physical straight stroke.
        # Its resolution is independent of the arbitrary number of FK samples:
        # splitting a resolved chord into sub-epsilon samples must not erase
        # its entire material volume (and thereby invalidate a recovered seam).
        # Equal FK intervals can straddle epsilon after translation and
        # rounding. Keeping only the larger intervals loses part of the
        # same resolved stroke, so use its chord for mixed traces too.
        all_valid=bool(valid.all())
        # Exact repeated positions lose no length when omitted. Keep their
        # original valid intervals and sphere sampling phase. Only coalesce
        # when filtering would actually discard displacement.
        if (affine and not all_valid and len(points)>1
                and np.any(edges[~valid] != 0.)
                and np.array_equal(normals,np.broadcast_to(normals[0],normals.shape))
                and np.linalg.norm(points[-1]-points[0])>PATH_POSITION_EPSILON):
            points=points[[0,-1]];normals=normals[[0,-1]]
            edges=np.diff(points,axis=0);lengths=np.linalg.norm(edges,axis=1)
            all_valid=True
        if affine:
            # Only a complete contiguous equal-normal union may be coalesced.
            affine=bool(all_valid
                        and np.array_equal(normals,np.broadcast_to(normals[0],normals.shape)))
        starts, ends = (points[:-1],points[1:]) if all_valid else (points[:-1][valid],points[1:][valid])
        if type(self.world) is CollisionWorld and points.dtype==np.float64:
            # deposit_many would compute precisely these same edges/norms.
            self.world._deposit_valid_edges(starts,edges if all_valid else edges[valid],
                                            lengths if all_valid else lengths[valid],height=thickness,width=width)
        else:
            self.world.deposit_many(starts, ends, height=thickness, width=width)
        if affine:
            # Constant rotations in a proven rigid chain make TCP(q(u)) an
            # affine line. Equal-cross-section adjacent boxes have exactly the
            # same union as this one box. Collision spheres remain unchanged.
            self.support.add(points[0],points[-1],normals[0],thickness,width)
        else:
            for start, end, normal in zip(starts, ends, normals[1:] if all_valid else normals[1:][valid]):
                self.support.add(start,end,normal,thickness,width)
        if geometry_complete:self.world.register_material_geometry(self.support)

    @timed('deposition.align_clearance')
    def _align_clearance_pose(self,candidate,point,reference_normal=None,limit=None,source_endpoint=None,end_reference=None,support_cache=None):
        """Reach an endpoint's rotations at the current TCP, without material."""
        arc_excluded = None
        arc_emitted_key = None
        if self._curve is not None and source_endpoint is not None:
            from .circle_path import affine_arc_gap_exceeded
            # The active cap is an upper bound on the possibly tighter
            # length-scaled tolerance in the ordinary interpolation check.
            cap = max(0., self.settings.chord_tolerance - self._curve['fit_error_mm'])
            if self.settings.segment_position_tolerance_factor:
                cap = min(cap, self.settings.position_tolerance)
            endpoint_array = np.asarray(source_endpoint, dtype=float)
            arc_key = ('_affine_arc_excluded', id(self._curve), self.current_point.tobytes(),
                       endpoint_array.tobytes(), cap)
            arc_emitted_key = ('_affine_arc_emitted', *arc_key[1:])
            if support_cache is not None and arc_key in support_cache:
                arc_excluded = support_cache[arc_key]
            else:
                arc_excluded = affine_arc_gap_exceeded(self._curve, self.current_point, endpoint_array, cap)
                if support_cache is not None:
                    support_cache[arc_key] = arc_excluded
            affine_axes = self.kinematics.generic_ik.affine_translation_axes
            if arc_excluded and self.kinematics.wrist_sequence and all(i in affine_axes for i in (0, 1, 2)):
                if support_cache is None or arc_emitted_key not in support_cache:
                    if support_cache is not None:
                        support_cache[arc_emitted_key] = True
                    self.audit.emit('alignment_preflight_rejected',
                                    'Aligned deposition fails source interpolation before travel',
                                    level='DEBUG', data={'affine_arc_bound': True})
                return False
        q=candidate.pose.q.copy()
        bed=candidate.pose.frames[self.machine.bed]
        head=candidate.pose.frames[self.machine.tool]
        physical=self._actual_point()
        if self.kinematics.wrist_sequence:
            q[:3]=transform_points(bed,physical)-head[:3,:3]@np.asarray(self.machine.tcp)
        else:
            normal = bed[:3,:3].T@candidate.pose.up
            tangent = bed[:3,:3].T@head[:3,:3]@self.kinematics.tool_tangent
            aligned = self.kinematics.generic_ik.affine_continuation(physical, normal, tangent, q, self.settings)
            if aligned is None or aligned.position_error > 1e-7:
                projected=self.kinematics.generic_ik.project_tcp(physical,q,self.audit)
                if projected is None:return False
                q=projected.q
            else:q = aligned.pose.q
        if np.any(q<self.kinematics.minimum) or np.any(q>self.kinematics.maximum):return False
        if np.allclose(q,self.q,atol=1e-10,rtol=0):return False
        if arc_excluded:
            affine_axes = self.kinematics.generic_ik.affine_translation_axes
            if all(i in affine_axes for i in np.flatnonzero(q != candidate.pose.q)):
                if support_cache is None or arc_emitted_key not in support_cache:
                    if support_cache is not None:
                        support_cache[arc_emitted_key] = True
                    self.audit.emit('alignment_preflight_rejected',
                                    'Aligned deposition fails source interpolation before travel',
                                    level='DEBUG', data={'affine_arc_bound': True})
                return False
        # The proposed aligned joints, sampled FK normals and commanded bead
        # height determine support. The source endpoint, not the possibly
        # displaced TCP, defines the fidelity/length bound and the local
        # contact exception. This interpolation preflight is independent of
        # the arrival collision query; run the cheap joint trace first so a
        # candidate that cannot follow the source edge is rejected without a
        # full endpoint pose collision check. Both gates are unchanged.
        target=transform_points(np.linalg.inv(candidate.pose.frames[self.machine.bed]),candidate.pose.tip)
        target=target if source_endpoint is None else np.asarray(source_endpoint,dtype=float)
        if not self._candidate_direct_interpolation_ok(candidate,target,start_q=q):
            self.audit.emit('alignment_preflight_rejected','Aligned deposition fails source interpolation before travel',level='DEBUG')
            return False
        pose=self.kinematics.forward(q)
        if not self._endpoint_clear(pose,physical).clear:return False
        normal=pose.frames[self.machine.bed][:3,:3].T@pose.up
        if reference_normal is not None and angle(normal,reference_normal)>(self.settings.orientation_tolerance if limit is None else limit)+1e-7:
            return False
        if end_reference is not None:
            # Evaluate the hypothetical *actual* joint trace before changing
            # the printer state, including nonaffine machines where the
            # reorientation seed cannot guarantee a constant build normal.
            from .quality import deposition_height
            from .instruction_shortcuts import ProofAudit
            points,normals=self._motion_trace(candidate.pose.q,target,start_q=q,start_point=point)
            trace_edges=np.diff(points,axis=0)
            trace_lengths=np.linalg.norm(trace_edges,axis=1)
            trace_valid=trace_lengths>PATH_POSITION_EPSILON
            if np.any(trace_valid):
                trace_ups=normals[1:] if trace_valid.all() else normals[1:][trace_valid]
                trace_tangents=((points[1:][trace_valid]-points[:-1][trace_valid])
                                / trace_lengths[trace_valid][:,None])
                projected=trace_ups-trace_tangents*np.einsum(
                    'ij,ij->i',trace_ups,trace_tangents)[:,None]
                if (not np.isfinite(projected).all()
                        or np.any(np.linalg.norm(projected,axis=1)<1e-8)):
                    return False
            u=np.linspace(0.,1.,len(points))[:,None]
            refs=(1-u)*reference_normal+u*np.asarray(end_reference)
            sizes=np.linalg.norm(refs,axis=1)
            if np.any(sizes<1e-8):return False
            refs/=sizes[:,None]
            deviation=float(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',normals,refs),-1.,1.))).max())
            if deviation>(180. if limit is None else limit)+1e-6:return False
            degraded=deviation>self.settings.orientation_tolerance+1e-6
            height=deposition_height(self._layer_thickness,deviation) if degraded else self._layer_thickness
            role=self._context['role']
            support_key = None
            if support_cache is not None:
                # Identical hypothetical traces have the same immutable
                # material-support result for the whole source segment. A
                # failed result can be reused exactly; accepted results still
                # use the ordinary checks and are not cached as certificates.
                support_key = (role, np.float64(height).tobytes(),
                               np.round(points,12).tobytes(),
                               np.round(normals,12).tobytes())
                if support_cache.get(support_key) is False:
                    self.audit.emit('alignment_support_rejected','Hypothetical aligned joint trace has no checked material support',level='DEBUG')
                    raise PlanningError('UNSUPPORTED_MOTION',
                                        'Identical hypothetical aligned trace already lacks material support')
            try:
                # Wall traces forbid bridges and have no anchor exemption, so
                # an unsupported real trace vertex already proves rejection.
                # Sample a bounded subset first; accepted candidates still run
                # the complete unchanged check_path/check_motion gates.
                if role not in ('infill','solid','external') and len(points)>16:
                    indices=np.unique(np.linspace(0,len(points)-1,12,dtype=int))
                    if not self.deposition_support.contacts(points[indices],normals[indices],height).all():
                        raise PlanningError('UNSUPPORTED_MOTION',
                                            'Prescreened hypothetical aligned trace lacks material support',
                                            samples=len(indices))
                assessment=self._supported_path
                if assessment is None or degraded:
                    assessment=self.deposition_support.check_path(points,normals,height,role,ProofAudit(self.audit),
                                                                  {**self._context,'assessment':'hypothetical_aligned_motion'})
                self.deposition_support.check_motion(points,normals,height,assessment,role=role)
            except PlanningError as exc:
                if exc.code not in ('UNSUPPORTED_MOTION','UNSUPPORTED_DEPOSITION'):raise
                if support_key is not None:
                    support_cache[support_key] = False
                self.audit.emit('alignment_support_rejected','Hypothetical aligned joint trace has no checked material support',level='DEBUG')
                raise
        contact=circle_interpolator(point,target,self._curve) if self._curve is not None else np.array([point,target])
        if not self.world.sweep(q,candidate.pose.q,contact).clear:
            self.audit.emit('alignment_preflight_rejected','Aligned deposition collides before travel',level='DEBUG')
            return False
        route=self._travel_routes(q,physical,normal)
        if route is None:return False
        self._retract()
        for index,state in enumerate(route):
            current=self.kinematics.forward(state)
            actual=transform_points(np.linalg.inv(current.frames[self.machine.bed]),current.tip)
            annotation=point if index==len(route)-1 else actual
            self._append(state,annotation,normal,'transform','transition',seconds=np.linalg.norm(actual-self.current_point)/self.settings.travel_speed)
        self._retract(undo=True)
        return True

    def _actual_point(self):
        pose=self.kinematics.forward(self.q)
        return transform_points(np.linalg.inv(pose.frames[self.machine.bed]),pose.tip)

    def _aligned_support(self,candidate,start,end,start_normal,end_normal):
        """Test proposed fixed-rotation deposition BEFORE any air reorientation.

        This is not an acceptance certificate: the final executed FK trace,
        volume, collision envelope and material contact are checked again.
        """
        from .quality import deposition_height
        from .instruction_shortcuts import ProofAudit
        start=self._actual_point()
        count=max(5,int(np.ceil(np.linalg.norm(end-start)/self.support.spacing))+1)
        u=np.linspace(0.,1.,count)[:,None]
        references=(1-u)*start_normal+u*end_normal
        sizes=np.linalg.norm(references,axis=1)
        if np.any(sizes<1e-8):return
        references/=sizes[:,None]
        normal=candidate.pose.frames[self.machine.bed][:3,:3].T@candidate.pose.up
        errors=np.degrees(np.arccos(np.clip(references@normal,-1.,1.)))
        maximum=float(errors.max());height=deposition_height(self._layer_thickness,maximum)
        normals=np.tile(normal,(count,1));points=start+u*(end-start)
        trial=ProofAudit(self.audit)
        assessment=self._supported_path
        if assessment is None or maximum>self.settings.orientation_tolerance+1e-6:
            assessment=self.deposition_support.check_path(points,normals,height,self._context['role'],trial,
                                               {**self._context,'assessment':'proposed_aligned_deposition'})
        self.deposition_support.check_motion(points,normals,height,assessment,role=self._context['role'])

    def _endpoint_clear(self,pose,point):
        """Reuse the exact append-only clear-pose certificate when available."""
        check=getattr(self.world,'_check_swept_pose',None)
        return check(pose,point) if check is not None else self.world.check_pose(pose,point)

    def _parent_clearance_direction(self,point,normal):
        # The parent-surface direction is only a proposal-ordering heuristic.
        # A private seam-recovery trial may prioritize the full unconstrained
        # heading family; the actual substrate and occupied material remain
        # present in all normal collision/support acceptance checks.
        if getattr(self, '_recovery_unguided_arrival', False):
            return None
        import trimesh
        chunk=getattr(self,'_active_chunk',None)
        if chunk is None or chunk.substrate is None:return None
        arm=self.kinematics.components['arm'].geometry
        center=point+normal*max(abs(arm.offset[2]-self.machine.tcp[2]),arm.height*.5)
        local=transform_points(np.linalg.inv(chunk.to_part),center)
        closest,_,_=trimesh.proximity.closest_point(chunk.substrate,[local])
        toward=chunk.to_part[:3,:3]@(closest[0]-local)
        transverse=toward-normal*np.dot(toward,normal)
        return unit(transverse) if np.isfinite(transverse).all() and np.linalg.norm(transverse)>1e-8 else None

    def _free_heading_groups(self,point,normal,tangent,mode,reference_normal=None,guided_only=False,limit=None):
        from .wrist import solve_wrist
        from .kinematics import Candidate
        n=unit(normal);heading=np.asarray(tangent)-n*np.dot(n,tangent)
        reference=n if reference_normal is None else unit(reference_normal)
        limit=self.settings.orientation_tolerance if limit is None else limit
        if np.linalg.norm(heading)<1e-10:return
        heading=unit(heading);side=np.cross(n,heading)
        targets=[]
        transverse=self._parent_clearance_direction(point,n)
        if transverse is not None:
            guide=unit(np.cross(n,transverse))
            targets.extend((guide,np.cross(n,guide),-guide,-np.cross(n,guide)))
        if not guided_only or not targets:
            targets.extend(np.cos(phi)*heading+np.sin(phi)*side for phi in np.arange(24)*np.pi/12)
        # This family explicitly frees the heading.  Keep the original
        # tangent-directed branches, and also solve the same tilted normal
        # with the tangent unconstrained once.  The latter retains the
        # current bed rotation and can be reached by a small wrist move,
        # while the tangent-directed branches remain necessary wherever a
        # preserved seed heading hits a channel wall.  Ordinary endpoint
        # collision, normal-reference and motion checks still decide all.
        free_options=solve_wrist(self.kinematics,point,n,tangent,self.q,self.settings,self.audit,False,False,False)
        for target_index,target in enumerate(targets):
            self.audit.checkpoint()
            options=solve_wrist(self.kinematics,point,n,target,self.q,self.settings,self.audit,True,False,False)
            if target_index==0 and free_options:options=[*free_options,*options]
            accepted=[]
            for candidate in options:
                pose=candidate.pose;bed=pose.frames[self.machine.bed][:3,:3]
                error=angle(pose.up,bed@reference)
                if error>limit+1e-7:continue
                # The complete endpoint check below includes the arm and
                # every other colliding component; an arm-only precheck
                # repeated the same material and bed collision work.
                if not self._endpoint_clear(pose,point).clear:continue
                accepted.append(Candidate(pose,candidate.score,candidate.position_error,error,0.,False,True,
                                          error>self.settings.orientation_tolerance+1e-6,candidate.endpoint_key))
            if accepted:
                accepted.sort(key=lambda c:c.score)
                self.audit.emit('free_heading_candidate','Found tool-body clearance using the unconstrained heading',level='DEBUG',
                                data={'point':point,'normal_error_degrees':accepted[0].orientation_error})
                yield accepted,mode

    def _normal_clearance_groups(self,point,normal,tangent,rotary,mode,limit=None,minimum=0.,
                                 maximum=None,above=None):
        from .wrist import solve_wrist, euler_states
        from .kinematics import Candidate
        from .quality import pose_quality, candidate_quality
        from scipy.spatial.transform import Rotation
        n=unit(normal)
        limit=self.settings.orientation_tolerance if limit is None else limit
        accepted_any=False
        roll_ready=False
        roll_bed_rotation=roll_world_point=roll_margin=roll_context=None
        transverse=np.asarray(tangent)-n*np.dot(n,tangent)
        if np.linalg.norm(transverse)<1e-10:return
        heading=unit(transverse);side=np.cross(n,heading)
        # An accepted posture may already lean toward the local clearance side.
        # Its tilt azimuth is a useful extra direction for finer intermediate
        # tilts; the ordinary eight-azimuth rings can miss a narrow clearance
        # window while this one stays inside the same normal-error order.
        pose=self.kinematics.forward(self.q);bed=pose.frames[self.machine.bed][:3,:3]
        current=unit(bed.T@pose.up)
        current_angle=float(angle(current,n))
        tilt=current-n*np.dot(current,n)
        guided={}
        if np.linalg.norm(tilt)>1e-8 and np.isfinite(current_angle):
            tilt=unit(tilt)
            for fraction in (.5,.75,1.):
                degrees=current_angle*fraction
                if minimum+1e-9<degrees<=limit+1e-9:
                    guided[degrees]=np.cos(np.deg2rad(degrees))*n+np.sin(np.deg2rad(degrees))*tilt
        radii=sorted({minimum+(limit-minimum)*f for f in (.25,.5,1.)} |
                     {r for r in (6.,12.,15.,20.,30.,45.,60.,90.,120.,150.,180.) if minimum<r<=limit} |
                     set(guided))
        if above is not None:radii=[r for r in radii if r>above+1e-9]
        if maximum is not None:radii=[r for r in radii if r<=maximum+1e-9]
        margin_check=getattr(self.world,'endpoint_clearance_margin',None)
        material_geometry=getattr(self.world,'has_material_geometry',None)
        if (margin_check is not None
                and (not (callable(material_geometry) and material_geometry())
                     or len(getattr(self.world,'centers',()))==0)):
            margin_check=None
        margin_context=(self.world.endpoint_margin_context(point)
                        if margin_check is not None and hasattr(self.world,'endpoint_margin_context') else None)
        def endpoint_clear(pose):
            if margin_check is not None:
                try:margin=float(margin_check(pose,point,1.0,context=margin_context))
                except TypeError:margin=float(margin_check(pose,point,1.0))
                # Advisory search-guidance filter, identical to the explicit
                # roll grid below; every nonnegative proposal still needs the
                # unchanged exact endpoint proof.
                if margin<=0.:return False
            return self._endpoint_clear(pose,point).clear
        for degrees in radii:
            radius=np.deg2rad(degrees)
            targets=[np.cos(radius)*n+np.sin(radius)*(np.cos(azimuth)*heading+np.sin(azimuth)*side)
                     for azimuth in np.arange(8)*np.pi/4]
            upward=np.array([0.,0.,1.])-n*n[2]
            if np.linalg.norm(upward)>1e-8:targets.insert(0,np.cos(radius)*n+np.sin(radius)*unit(upward))
            if degrees in guided:targets.append(guided[degrees])
            for target_index,target in enumerate(targets):
                self.audit.checkpoint()
                target_heading=unit(heading-target*np.dot(heading,target))
                options=solve_wrist(self.kinematics,point,target,target_heading,self.q,self.settings,self.audit,rotary,False,False)
                accepted=[]
                for candidate in options:
                    pose=candidate.pose;bed=pose.frames[self.machine.bed][:3,:3]
                    normal_error=angle(pose.up,bed@n)
                    tangent_error=angle(pose.frames[self.machine.tool][:3,:3]@self.kinematics.tool_tangent,bed@heading) if rotary else 0.
                    if normal_error>limit+1e-7 or (rotary and tangent_error>self.settings.orientation_tolerance+1e-7):continue
                    # endpoint_clear checks every colliding component,
                    # including the arm, so no arm-only precheck is needed.
                    if not endpoint_clear(pose):continue
                    accepted.append(Candidate(pose,candidate.score,candidate.position_error,normal_error,tangent_error,rotary,True,
                                              max(normal_error,tangent_error)>self.settings.orientation_tolerance+1e-6,candidate.endpoint_key))
                if not accepted and not rotary and self.kinematics.wrist_sequence:
                    # The analytic wrist families inherit a roll from the
                    # current or home head.  A narrow arm/body window can need
                    # an explicit roll around the tilted tool axis while the
                    # current bed is held.  These are admitted free-heading
                    # proposals only; exact endpoint, route and later motion
                    # checks remain mandatory.
                    if not roll_ready:
                        current_pose=self.kinematics.forward(self.q)
                        current_bed=current_pose.frames[self.machine.bed]
                        roll_bed_rotation=current_bed[:3,:3]
                        roll_world_point=transform_points(current_bed,point)
                        roll_margin=margin_check
                        roll_context=margin_context
                        roll_ready=True
                    goal=np.column_stack((np.cross(target_heading,target),target_heading,target))
                    for roll in (0.,-15.,15.,-30.,30.,-45.,45.,-60.,60.,-90.,90.,180.):
                        self.audit.checkpoint()
                        part_rotation=(Rotation.from_rotvec(target*np.deg2rad(roll)).as_matrix()@goal)
                        rotation=roll_bed_rotation@part_rotation
                        wrist=list(euler_states(rotation,self.kinematics.wrist_sequence,
                                                self.kinematics.minimum[6:9],self.kinematics.maximum[6:9],self.q[6:9]))
                        if not wrist:continue
                        q=self.q.copy()
                        q[6:9]=min(wrist,key=lambda v:float(np.abs(v-self.q[6:9]).sum()))
                        q[:3]=roll_world_point-rotation@np.asarray(self.machine.tcp)
                        if np.any(q<self.kinematics.minimum) or np.any(q>self.kinematics.maximum):continue
                        pose=self.kinematics.forward(q)
                        position_error=float(np.linalg.norm(pose.tip-roll_world_point))
                        if position_error>self.settings.position_tolerance:continue
                        normal_error=angle(pose.up,pose.frames[self.machine.bed][:3,:3]@n)
                        if normal_error>limit+1e-7:continue
                        if roll_margin is not None:
                            try:
                                margin=roll_margin(pose,point,1.0,context=roll_context)
                            except TypeError:
                                margin=roll_margin(pose,point,1.0)
                            # Positive margin is only an advisory seed filter.
                            # The accepted pose still passes _endpoint_clear.
                            if margin<=0.:continue
                        if not self._endpoint_clear(pose,point).clear:continue
                        score=pose_quality(self.kinematics,pose,roll_world_point,self.q)
                        accepted.append(Candidate(pose,score,position_error,normal_error,0.,False,True,
                                                  normal_error>self.settings.orientation_tolerance+1e-6))
                        self.audit.emit('normal_roll_clearance_candidate',
                                        'Found endpoint clearance with an explicit roll about the tilted tool axis',
                                        level='DEBUG',data={'normal_error_degrees':normal_error,
                                          'roll_degrees':roll,'tilt_degrees':degrees,
                                          'target_index':target_index,'point':point})
                        break
                if accepted:
                    accepted_any=True
                    accepted.sort(key=lambda c:c.score)
                    self.audit.emit('normal_clearance_candidate','Found endpoint clearance within the requested normal tolerance',
                                    level='DEBUG',data={'normal_error_degrees':accepted[0].orientation_error,
                                                      'tangent_error_degrees':accepted[0].tangent_error,'point':point})
                    yield accepted,mode
        if (not accepted_any and not rotary and self.kinematics.wrist_sequence
                and limit > self.settings.orientation_tolerance+1e-6
                and getattr(self.world,'endpoint_clearance_margin',None) is not None):
            # The coarse normal/azimuth rings can miss a narrow arm/body
            # clearance window, and a discrete roll grid around those rings
            # can still miss its azimuth center.  When the full free-heading
            # quality cone found no clear endpoint, sample a bounded
            # deterministic SO(3) grid with the current bed and refine the
            # best advisory-margin seeds.  Every accepted endpoint still
            # passes the exact endpoint proof and all route sweeps.
            if not roll_ready:
                current_pose=self.kinematics.forward(self.q)
                current_bed=current_pose.frames[self.machine.bed]
                roll_bed_rotation=current_bed[:3,:3]
                roll_world_point=transform_points(current_bed,point)
                roll_margin=getattr(self.world,'endpoint_clearance_margin',None)
                roll_context=(self.world.endpoint_margin_context(point)
                              if roll_margin is not None and hasattr(self.world,'endpoint_margin_context')
                              else None)
                roll_ready=True
            def evaluate_global(part_rotation):
                self.audit.checkpoint()
                rotation=roll_bed_rotation@part_rotation
                wrist=list(euler_states(rotation,self.kinematics.wrist_sequence,
                                        self.kinematics.minimum[6:9],self.kinematics.maximum[6:9],self.q[6:9]))
                if not wrist:return None
                q=self.q.copy()
                q[6:9]=min(wrist,key=lambda v:float(np.abs(v-self.q[6:9]).sum()))
                q[:3]=roll_world_point-rotation@np.asarray(self.machine.tcp)
                if np.any(q<self.kinematics.minimum) or np.any(q>self.kinematics.maximum):return None
                pose=self.kinematics.forward(q)
                position_error=float(np.linalg.norm(pose.tip-roll_world_point))
                if position_error>self.settings.position_tolerance:return None
                normal_error=angle(pose.up,pose.frames[self.machine.bed][:3,:3]@n)
                if normal_error>limit+1e-7:return None
                if above is not None and normal_error<=above+1e-9:return None
                if maximum is not None and normal_error>maximum+1e-9:return None
                try:
                    margin=float(roll_margin(pose,point,1.0,context=roll_context))
                except TypeError:
                    margin=float(roll_margin(pose,point,1.0))
                return q,pose,position_error,normal_error,margin
            def append_global(q,pose,position_error,normal_error):
                if any(np.array_equal(c.pose.q,q) for c in accepted_global):return
                score=pose_quality(self.kinematics,pose,roll_world_point,self.q)
                accepted_global.append(Candidate(pose,score,position_error,normal_error,0.,False,True,
                                                 normal_error>self.settings.orientation_tolerance+1e-6))
            accepted_global=[]
            try:
                with self.audit.optional_search_deadline(min(8.,max(3.5,float(self.settings.arrival_time_limit)*.12))):
                    golden=np.pi*(3.-np.sqrt(5.))
                    negative=[]
                    for up_index in range(240):
                        zc=1.-2.*(up_index+.5)/240
                        radius=max(0.,1.-zc*zc)**.5
                        phi=up_index*golden
                        axis=np.array([radius*np.cos(phi),radius*np.sin(phi),zc])
                        reference=np.array([1.,0.,0.]) if abs(axis[0])<.9 else np.array([0.,1.,0.])
                        e1=unit(reference-axis*(reference@axis));e2=np.cross(axis,e1)
                        base=np.column_stack((e1,e2,axis))
                        for roll_index in range(8):
                            part_rotation=(Rotation.from_rotvec(axis*(roll_index*np.pi/4.)).as_matrix()@base)
                            evaluated=evaluate_global(part_rotation)
                            if evaluated is None:continue
                            q,pose,position_error,normal_error,margin=evaluated
                            if margin>0.:
                                if self._endpoint_clear(pose,point).clear:
                                    append_global(q,pose,position_error,normal_error)
                            else:
                                negative.append((margin,part_rotation))
                    if not accepted_global and negative:
                        from scipy.optimize import minimize
                        negative.sort(key=lambda item:-item[0])
                        for _,seed_rotation in negative[:3]:
                            self.audit.checkpoint()
                            def objective(delta):
                                part_rotation=(Rotation.from_rotvec(delta).as_matrix()@seed_rotation)
                                evaluated=evaluate_global(part_rotation)
                                return 1e6 if evaluated is None else -float(evaluated[4])
                            result=minimize(objective,np.zeros(3),method='Nelder-Mead',
                                            options={'maxiter':120,'xatol':1e-4,'fatol':1e-6})
                            part_rotation=(Rotation.from_rotvec(result.x).as_matrix()@seed_rotation)
                            evaluated=evaluate_global(part_rotation)
                            if evaluated is None:continue
                            q,pose,position_error,normal_error,margin=evaluated
                            if margin>0. and self._endpoint_clear(pose,point).clear:
                                append_global(q,pose,position_error,normal_error)
            except PlanningError as exc:
                if exc.code!='SEGMENT_TIME_LIMIT':raise
                self.audit.checkpoint()
            if accepted_global:
                accepted_global.sort(key=candidate_quality)
                self.audit.emit('normal_global_clearance_candidate',
                                'Found endpoint clearance with bounded global orientation margin search',
                                level='DEBUG',data={'count':len(accepted_global),
                                  'normal_error_degrees':accepted_global[0].orientation_error,
                                  'method':'bounded_fibonacci_orientation_margin','point':point})
                yield accepted_global,mode
        if not rotary:
            # Try the local bed-fixed normal-clearance family before the
            # unconstrained heading sweep.  The general radii loop above
            # keeps the current bed and lists the nearest legal wrist
            # orientations first; a heading-free family is the fallback when
            # those local postures are not clear, not a prerequisite for them.
            if minimum==0:yield from self._free_heading_groups(point,n,tangent,mode,limit=limit)
            toward=self._parent_clearance_direction(point,n)
            if toward is not None:
                for fraction in (.25,.5,.75,1.):
                    radius=np.deg2rad(minimum+(limit-minimum)*fraction)
                    target=np.cos(radius)*n-np.sin(radius)*toward
                    yield from self._free_heading_groups(point,target,tangent,mode,reference_normal=n,guided_only=True,limit=limit)

    @timed('deposition.direct_interpolation')
    def _candidate_direct_interpolation_ok(self, candidate, point, *, start_q=None):
        """A geometrically exact endpoint is not necessarily a valid print move.

        Quality ranks *feasible motions*, not disconnected endpoint poses.
        Prefer endpoints whose actual joint interpolation already follows the
        intended bead, then retain the normal quality ordering among those.
        The full swept-collision, material-support and normal checks are still
        performed by _print_segment before any material is committed.
        """
        start = np.asarray(self.current_point, dtype=float)
        end = np.asarray(point, dtype=float)
        chord = float(np.linalg.norm(end - start))
        if chord <= PATH_POSITION_EPSILON:
            return False
        curve = self._curve
        expected_length = (circle_length(start, end, curve) if curve is not None else chord)
        if expected_length <= PATH_POSITION_EPSILON:
            return False
        q = np.asarray(candidate.pose.q, dtype=float)
        start_q = self.q if start_q is None else np.asarray(start_q, dtype=float)
        if curve is None and getattr(self.kinematics, '_head_euler_apply', None) is not None:
            sx, sy, sz = float(start[0]), float(start[1]), float(start[2])
            ex, ey, ez = float(end[0]), float(end[1]), float(end[2])
            q0l = start_q.tolist()
            q1l = q.tolist()
            pt_fn = self.kinematics.part_point_scalar
            asx, asy, asz = pt_fn(q0l)
            aex, aey, aez = pt_fn(q1l)
            cdx, cdy, cdz = aex - asx, aey - asy, aez - asz
            if math.sqrt(cdx*cdx + cdy*cdy + cdz*cdz) > expected_length*1.05+1e-10:
                return False
            tolerance = self.settings.chord_tolerance + self.settings.position_tolerance
            if getattr(self.settings, 'segment_position_tolerance_factor', 0.):
                tolerance = min(tolerance, scaled_position_tolerance(self.settings, expected_length))
            tol2 = tolerance * tolerance
            dsx, dsy, dsz = asx - sx, asy - sy, asz - sz
            dex, dey, dez = aex - ex, aey - ey, aez - ez
            if dsx*dsx + dsy*dsy + dsz*dsz > tol2 or dex*dex + dey*dey + dez*dez > tol2:
                return False
            amx, amy, amz = pt_fn((
                0.5*(q0l[0]+q1l[0]), 0.5*(q0l[1]+q1l[1]), 0.5*(q0l[2]+q1l[2]),
                0.5*(q0l[3]+q1l[3]), 0.5*(q0l[4]+q1l[4]), 0.5*(q0l[5]+q1l[5]),
                0.5*(q0l[6]+q1l[6]), 0.5*(q0l[7]+q1l[7]), 0.5*(q0l[8]+q1l[8]),
            ))
            dmx, dmy, dmz = amx - 0.5*(sx+ex), amy - 0.5*(sy+ey), amz - 0.5*(sz+ez)
            if dmx*dmx + dmy*dmy + dmz*dmz > tol2:
                return False
            a1x, a1y, a1z = pt_fn((
                q0l[0]+0.25*(q1l[0]-q0l[0]), q0l[1]+0.25*(q1l[1]-q0l[1]), q0l[2]+0.25*(q1l[2]-q0l[2]),
                q0l[3]+0.25*(q1l[3]-q0l[3]), q0l[4]+0.25*(q1l[4]-q0l[4]), q0l[5]+0.25*(q1l[5]-q0l[5]),
                q0l[6]+0.25*(q1l[6]-q0l[6]), q0l[7]+0.25*(q1l[7]-q0l[7]), q0l[8]+0.25*(q1l[8]-q0l[8]),
            ))
            d1x, d1y, d1z = a1x - (sx+0.25*(ex-sx)), a1y - (sy+0.25*(ey-sy)), a1z - (sz+0.25*(ez-sz))
            if d1x*d1x + d1y*d1y + d1z*d1z > tol2:
                return False
            a3x, a3y, a3z = pt_fn((
                q0l[0]+0.75*(q1l[0]-q0l[0]), q0l[1]+0.75*(q1l[1]-q0l[1]), q0l[2]+0.75*(q1l[2]-q0l[2]),
                q0l[3]+0.75*(q1l[3]-q0l[3]), q0l[4]+0.75*(q1l[4]-q0l[4]), q0l[5]+0.75*(q1l[5]-q0l[5]),
                q0l[6]+0.75*(q1l[6]-q0l[6]), q0l[7]+0.75*(q1l[7]-q0l[7]), q0l[8]+0.75*(q1l[8]-q0l[8]),
            ))
            d3x, d3y, d3z = a3x - (sx+0.75*(ex-sx)), a3y - (sy+0.75*(ey-sy)), a3z - (sz+0.75*(ez-sz))
            if d3x*d3x + d3y*d3y + d3z*d3z > tol2:
                return False
            total = (
                math.sqrt((a1x-asx)**2 + (a1y-asy)**2 + (a1z-asz)**2)
                + math.sqrt((amx-a1x)**2 + (amy-a1y)**2 + (amz-a1z)**2)
                + math.sqrt((a3x-amx)**2 + (a3y-amy)**2 + (a3z-amz)**2)
                + math.sqrt((aex-a3x)**2 + (aey-a3y)**2 + (aez-a3z)**2)
            )
            return length_ok(self.settings, total / expected_length)
        start_pose = self.kinematics.forward(start_q)
        actual_start = rigid_inverse_point(start_pose.frames[self.machine.bed], start_pose.tip)
        actual_end = rigid_inverse_point(candidate.pose.frames[self.machine.bed], candidate.pose.tip)
        if float(np.linalg.norm(actual_end - actual_start)) > expected_length*1.05+1e-10:
            return False
        tolerance = (max(0.,self.settings.chord_tolerance-curve['fit_error_mm'])
                     if curve is not None else self.settings.chord_tolerance+self.settings.position_tolerance)
        if getattr(self.settings,'segment_position_tolerance_factor',0.):
            tolerance=min(tolerance,scaled_position_tolerance(self.settings,expected_length))
        endpoint_error = max(float(np.linalg.norm(actual_start-start)),
                             float(np.linalg.norm(actual_end-end)))
        if endpoint_error > tolerance:
            return False
        if curve is None:
            delta_q = q - start_q
            mid_actual, _ = self.kinematics.part_poses((start_q + 0.5 * delta_q)[None, :])
            mid_desired = start + 0.5 * (end - start)
            if float(np.linalg.norm(mid_actual[0] - mid_desired)) > tolerance:
                return False
            ends_actual, _ = self.kinematics.part_poses(start_q + delta_q * _DIRECT_INTERP_ENDS_COL)
            ends_desired = start + _DIRECT_INTERP_ENDS_COL * (end - start)
            if float(np.linalg.norm(ends_actual - ends_desired, axis=1).max()) > tolerance:
                return False
            samples5 = np.vstack((actual_start, ends_actual[0], mid_actual[0], ends_actual[1], actual_end))
        else:
            actual, _ = self.kinematics.part_poses(start_q + (q-start_q)*_DIRECT_INTERP_SAMPLES_COL)
            desired = np.asarray(list(map(circle_interpolator(start, end, curve), _DIRECT_INTERP_SAMPLES)))
            if float(np.linalg.norm(actual-desired, axis=1).max()) > tolerance:
                return False
            samples5 = np.vstack((actual_start, actual, actual_end))
        ratio = float(np.linalg.norm(np.diff(samples5,axis=0),axis=1).sum())/expected_length
        return length_ok(self.settings, ratio)

    def _short_field_candidates(self, candidate, point, normal, tangent, rotary):
        """Backtrack a remote orientation proposal onto a feasible short bead.

        The certified affine translation axes restore the TCP at the source
        endpoint for every trial; interpolate the other joint coordinates
        only. This is a proposal family, not a relaxation of motion proof.
        """
        from .quality import pose_quality, candidate_quality
        kin = self.kinematics
        start = np.asarray(self.q)
        delta = candidate.pose.q-start
        if not np.any(np.abs(delta[kin.rotary])>1e-7):
            return []
        offset = self._actual_point()-self.current_point
        if np.linalg.norm(offset)>self.settings.position_tolerance+1e-9:
            return []
        # A previous checked TCP offset is carried along the source chord,
        # not amplified by snapping back to the nominal point on a tiny edge.
        target = np.asarray(point)+offset
        n = unit(normal)
        t = np.asarray(tangent)-n*np.dot(n,tangent)
        if rotary and np.linalg.norm(t)<=1e-10:
            return []
        if np.linalg.norm(t)>1e-10:t=unit(t)
        results=[]
        for exponent in range(1,13):
            self.audit.checkpoint()
            fraction=2.**(-exponent)
            seed=start+fraction*delta
            pose=kin.forward(seed)
            bed=pose.frames[self.machine.bed]
            trial_normal=bed[:3,:3].T@pose.up
            option=kin.generic_ik.affine_continuation(target,trial_normal,tangent,seed,self.settings)
            if option is None or option.position_error>1e-8:
                from .kinematics import Candidate
                projected=kin.generic_ik.project_tcp(target,seed,self.audit)
                if projected is None:continue
                nominal=transform_points(projected.frames[self.machine.bed],target)
                option=Candidate(projected,pose_quality(kin,projected,nominal,start),
                                 float(np.linalg.norm(projected.tip-nominal)),0.,0.,False)
            if not np.any(np.abs(option.pose.q-start)[kin.rotary]>1e-7):continue
            if not self._candidate_direct_interpolation_ok(option,point):continue
            pose=option.pose;bed=pose.frames[self.machine.bed]
            normal_error=angle(pose.up,bed[:3,:3]@n)
            tangent_error=(angle(pose.frames[self.machine.tool][:3,:3]@kin.tool_tangent,bed[:3,:3]@t) if rotary else 0.)
            heading_ok=tangent_error<=self.settings.orientation_tolerance+1e-7
            if rotary and not heading_ok and not self.settings.allow_planar_fallback:continue
            nominal=transform_points(bed,point)
            position_error=float(np.linalg.norm(pose.tip-nominal))
            if position_error>self.settings.position_tolerance+1e-9:continue
            degraded=normal_error>self.settings.orientation_tolerance+1e-7
            option=replace(option,score=pose_quality(kin,pose,nominal,start),
                           position_error=position_error,orientation_error=normal_error,
                           tangent_error=tangent_error,rotary=bool(rotary and heading_ok),degraded=degraded)
            mode='quality_fallback' if degraded else 'planar_fallback' if rotary and not heading_ok else 'rotary'
            results.append((option,mode))
            # Try a small family of feasible step sizes; the remote endpoint
            # and ordinary recovery remain eligible if these are rejected.
            if len(results)>=3:break
        return sorted(results,key=lambda item:candidate_quality(item[0]))

    def _field_normal_recovery(self, point, normal, tangent, held_normal, candidates):
        """Try returning toward the mapped normal over several short edges."""
        from .quality import pose_quality

        kin = self.kinematics
        offset = self._actual_point()-self.current_point
        if np.linalg.norm(offset) > self.settings.position_tolerance:
            return
        held_error = angle(held_normal, normal)
        for candidate in candidates:
            delta = candidate.pose.q-self.q
            for fraction in (.5, .25, .125, .0625):
                self.audit.checkpoint()
                trial = self.q+fraction*delta
                pose = kin.forward(trial)
                trial_normal = pose.frames[self.machine.bed][:3, :3].T @ pose.up
                error = angle(trial_normal, normal)
                if error >= held_error-1e-5:
                    continue
                recovered = kin.generic_ik.affine_continuation(
                    point+offset, trial_normal, tangent, trial, self.settings)
                if recovered is None:
                    continue
                target = transform_points(recovered.pose.frames[self.machine.bed], point)
                position_error = float(np.linalg.norm(recovered.pose.tip-target))
                if position_error > self.settings.position_tolerance:
                    continue
                if self._candidate_direct_interpolation_ok(recovered, point):
                    yield replace(recovered, score=pose_quality(kin, recovered.pose, target, self.q),
                                  position_error=position_error, orientation_error=error,
                                  degraded=error>self.settings.orientation_tolerance)

    @timed('deposition.candidates')
    def _deposition_candidate_groups(self, point, normal, tangent, rotary, search=None):
        from .quality import held_translation_is_local_optimum, ideal_geometry, pose_quality, candidate_quality
        mode = "rotary" if rotary else "planar_fallback" if self._contour_fallback else "rotary" if self._field_active else "conventional"
        if rotary and getattr(self,'_prefer_bed_yaw',False) and self._curve is None:
            from .rotary_heading import deposition_candidates
            for candidate in deposition_candidates(self,point,normal,tangent):
                yield [candidate],'rotary' 
        # Keep the fast affine path for locally straight deposition. In a
        # truly curved contour the same candidate is a checked *fallback*,
        # not proof that rotating the bed/tool is unnecessary. Yielding it
        # first used to terminate the search before any rotary candidate was
        # tried. Reorder, do not prohibit, the valid nonrotary alternative.
        direct_checks={}
        has_arm=any(c.name=='arm' for c in self.world.components)
        def direct(candidate, target):
            key=(np.asarray(self.q,dtype=float).tobytes(),np.asarray(self.current_point,dtype=float).tobytes(),
                 np.asarray(candidate.pose.q,dtype=float).tobytes(),np.asarray(target,dtype=float).tobytes())
            if key not in direct_checks:
                arm_clear=(not has_arm or self.world.check_pose(candidate.pose,target,only='arm').clear)
                direct_checks[key]=(arm_clear and self._candidate_direct_interpolation_ok(candidate,target))
            else:self.plan.stats['identical_interpolation_reuses']=self.plan.stats.get('identical_interpolation_reuses',0)+1
            return direct_checks[key]
        deferred_affine = []
        adjusted_continuations = []
        high_normal_error = None
        local_options = []
        # Free-heading field strokes can admit both an upright bed-driven
        # normal-following solution and a mixed bed/head rotation. Compare
        # their real golden costs with the held posture, not their labels.
        first_held=None
        if (self._field_active and not rotary and self._curve is None
                and not getattr(self,'_source_heading_required',False)):
            first_held=self.kinematics.generic_ik.affine_continuation(point,normal,tangent,self.q,self.settings)
            if (first_held is not None and ideal_geometry(first_held)
                    and candidate_quality(first_held)[3]==0.
                    and direct(first_held,point)):
                yield [first_held],'conventional'
            else:first_held=None
        if (self._field_active and not rotary
                and not getattr(self, '_source_heading_required', False)
                and self._curve is None):
            for upright in (True, False):
                self.audit.checkpoint()
                normal_follow = self.kinematics.generic_ik.rotary_orientation_continuation(
                    point, normal, tangent, self.q, self.settings, rotary=False, upright=upright)
                if (normal_follow is not None and not normal_follow.degraded
                        and np.any(np.abs(normal_follow.pose.q-self.q)[self.kinematics.rotary] > 1e-7)
                        and direct(normal_follow, point)
                        and not any(np.array_equal(normal_follow.pose.q,c.pose.q) for c,_ in local_options)):
                    self.audit.emit('field_rotary_probe',
                        'Checking moving normal-following deposition against golden geometric costs',
                        level='DEBUG', data={'orientation_error_degrees':normal_follow.orientation_error,
                                             'heading_constrained':False,'upright':upright})
                    local_options.append((normal_follow,'rotary'))
        if self._curve is None:
            held = self.kinematics.generic_ik.affine_continuation(
                point, normal, tangent, self.q, self.settings, rotary=rotary)
            if (held is not None and not held.degraded
                    and direct(held, point)):
                if rotary:
                    if self.settings.allow_planar_fallback:
                        deferred_affine.append((held, 'planar_fallback'))
                elif first_held is None or not np.array_equal(held.pose.q,first_held.pose.q):
                    local_options.append((held,'conventional'))
        for option,selected in sorted(local_options,key=lambda pair:candidate_quality(pair[0])):
            yield [option], selected
        # For a generic-axis straight source edge with optional heading, the
        # current posture may already attain all three geometric lower bounds
        # and exact source normal. Try local rotary intent before the checked
        # free-heading translation; do not spend the recovery budget on distant
        # rotary endpoints before this equivalent geometric solution.
        if (rotary and self._curve is None and self.settings.allow_planar_fallback
                and self.settings.instruction_shortcut_version >= 5
                and not self.kinematics.wrist_sequence and not self.kinematics.analytic_cartesian):
            local = self.kinematics.generic_ik
            free = local.affine_continuation(point, normal, tangent, self.q, self.settings, rotary=False)
            if (free is not None and not free.degraded and ideal_geometry(free)
                    and candidate_quality(free)[3] == 0. and direct(free, point)):
                try:
                    with self.audit.optional_search_deadline(0.5):
                        preferred = local.rotary_orientation_continuation(
                            point, normal, tangent, self.q, self.settings, rotary=True)
                        if not (preferred is not None and not preferred.degraded
                                and ideal_geometry(preferred) and candidate_quality(preferred)[3] == 0.
                                and np.any(np.abs(preferred.pose.q-self.q)[self.kinematics.rotary]>1e-7)
                                and direct(preferred, point)):
                            preferred = None
                except PlanningError as exc:
                    if exc.code != 'SEGMENT_TIME_LIMIT': raise
                    self.audit.checkpoint()
                    preferred = None
                if preferred is not None:
                    yield [preferred], mode
                yield [free], 'planar_fallback'
        if (self._field_active and self._curve is None and search is not None
                and np.linalg.norm(np.asarray(point)-self.current_point)<=self.support.spacing
                and (not rotary or self.settings.allow_planar_fallback)):
            # Full nominal and ideal local families remain preferred. A
            # failed exact continuation can still recover on the same source
            # edge without forcing a remote rotary endpoint.
            for option,selected in self._local_contact_continuations(point,normal,tangent,rotary):
                if not any(np.array_equal(option.pose.q,c.pose.q) for c,_ in local_options):
                    # Do not accept nonideal geometry before the global
                    # preferred-contact families have been given their turn.
                    if ideal_geometry(option):yield [option],selected
                    else:deferred_affine.append((option,selected))
        general_field = (self._field_active and self._curve is None
                         and not (self.kinematics.wrist_sequence or self.kinematics.analytic_cartesian))
        if (general_field and self._target_start_normal is not None
                and (not rotary or self.settings.allow_planar_fallback)):
            # A short field span must not magnify a prior bounded TCP offset by
            # steering back to the nominal endpoint mid-extrusion. Translate
            # by the original part-space edge with the accepted axes held.
            kin = self.kinematics
            start_pose = kin.forward(self.q)
            bed_rotation = start_pose.frames[self.machine.bed][:3, :3]
            held_normal = bed_rotation.T@start_pose.up
            offset = self._actual_point()-self.current_point
            offset_length = float(np.linalg.norm(offset))
            start_error = angle(held_normal, self._target_start_normal)
            adjusted = start_error > self.settings.orientation_tolerance+1e-6
            if adjusted and np.cos(np.deg2rad(max(start_error, angle(held_normal, normal)))) < 1/3:
                high_normal_error = held_normal
            if adjusted or 1e-9 < offset_length <= self.settings.position_tolerance:
                targets = [point] if offset_length <= 1e-9 else [point+offset, point]
                for target in targets:
                    candidate = kin.generic_ik.affine_continuation(target, held_normal, tangent, self.q, self.settings)
                    if candidate is None or candidate.position_error > 1e-7:
                        continue
                    error = angle(held_normal, normal)
                    degraded = error > self.settings.orientation_tolerance
                    shift = float(np.linalg.norm(target-point))
                    if shift > self.settings.position_tolerance:
                        continue
                    selected = 'quality_fallback' if degraded else 'planar_fallback' if rotary else mode
                    nominal_target=transform_points(candidate.pose.frames[kin.machine.bed],point)
                    option = replace(candidate, score=pose_quality(kin,candidate.pose,nominal_target,self.q),
                                     position_error=shift, orientation_error=error, degraded=degraded)
                    if rotary or high_normal_error is not None:
                        deferred_affine.append((option, selected))
                        anchor = self._field_adjustment
                        cone = self.settings.orientation_tolerance
                        same_adjustment = (anchor is not None and self._affine_deposition(anchor[0])
                                           and max(angle(anchor[1], self._target_start_normal),
                                                   angle(anchor[1], normal)) <= cone+1e-6
                                           and max(start_error, error) <= anchor[2]+cone+1e-6)
                        if (adjusted and degraded and self._path_beads
                                and self.plan.instructions[-1].mode == 'quality_fallback'
                                and np.cos(np.deg2rad(error)) >= 1/3
                                and (error <= start_error+1e-6 or same_adjustment)):
                            adjusted_continuations.append(option)
                    else:
                        yield [option], selected
        if (self.kinematics.wrist_sequence and self._field_active and self._curve is None
                and self._target_start_normal is not None
                and (not rotary or self.settings.allow_planar_fallback)):
            from .kinematics import Candidate
            pose=self.kinematics.forward(self.q);bed=pose.frames[self.machine.bed];head=pose.frames[self.machine.tool]
            q=self.q.copy();q[:3]=transform_points(bed,point)-head[:3,:3]@np.asarray(self.machine.tcp)
            if np.all(q>=self.kinematics.minimum) and np.all(q<=self.kinematics.maximum):
                held=self.kinematics.forward(q);target=transform_points(bed,point)
                error=angle(held.up,bed[:3,:3]@normal)
                candidate=Candidate(held,pose_quality(self.kinematics,held,target,self.q),
                    float(np.linalg.norm(held.tip-target)),error,0.,False,True,error>self.settings.orientation_tolerance)
                adjusted_start=angle(pose.up,bed[:3,:3]@self._target_start_normal)>self.settings.orientation_tolerance+1e-6
                if adjusted_start and ideal_geometry(candidate):
                    # Zero attains the lower bound of ALL three user geometry
                    # objectives. Try this coherent straight continuation
                    # of an already adjusted field posture before optional
                    # posture discovery. Initial normal alignment keeps its
                    # ordinary preference. Source-normal angle
                    # is a soft tie preference, never a feasibility cap.
                    # The ordinary executed-motion checks still decide it.
                    selected=('quality_fallback' if candidate.degraded else
                              'planar_fallback' if rotary else mode)
                    if rotary:
                        deferred_affine.append((candidate, selected))
                    else:
                        yield [candidate],selected
        if search is not None and self._supported_path is None and not search.get('preferred_tried'):
            # Known-material witnesses precede expensive unproven nominal
            # contact when the contour's nominal substrate test has failed.
            search['preferred_tried']=True
            for c,selected in self._preferred_clearance_candidates(point,normal,tangent,rotary,mode,deposition=True):
                yield [c],selected
        compensated=None
        if self.kinematics.wrist_sequence and (not rotary or self.settings.allow_planar_fallback):
            from .kinematics import Candidate
            offset=self._actual_point()-self.current_point
            if 1e-9<np.linalg.norm(offset)<=self.settings.position_tolerance+1e-7:
                pose=self.kinematics.forward(self.q);bed=pose.frames[self.machine.bed];head=pose.frames[self.machine.tool]
                q=self.q.copy();q[:3]=transform_points(bed,point+offset)-head[:3,:3]@np.asarray(self.machine.tcp)
                if np.all(q>=self.kinematics.minimum) and np.all(q<=self.kinematics.maximum):
                    held=self.kinematics.forward(q);target=transform_points(bed,point)
                    error=angle(held.up,bed[:3,:3]@normal)
                    compensated=Candidate(held,pose_quality(self.kinematics,held,target,self.q),
                        float(np.linalg.norm(held.tip-target)),error,0.,False,True,error>self.settings.orientation_tolerance)
        from .normal_clearance import bed_arm_normal_obstruction
        blocked=bed_arm_normal_obstruction(self.kinematics,self.world,point,normal,self.settings.orientation_tolerance)
        if blocked:
            self.audit.emit('normal_cone_obstruction','Proved bed/arm overlap throughout the ordinary normal cone',level='DEBUG',data=blocked)
            from .quality import normal_quality_limit
            from .kinematics import Candidate
            limit=normal_quality_limit(self.settings)
            cap_blocked=bed_arm_normal_obstruction(self.kinematics,self.world,point,normal,limit)
            if cap_blocked:
                self.audit.emit('quality_cone_obstruction','Proved bed/arm overlap throughout the permitted quality cone',level='DEBUG',data=cap_blocked)
                return
            if compensated is not None:yield [compensated],'quality_fallback'
            if not rotary or self.settings.allow_planar_fallback:
                pose=self.kinematics.forward(self.q);bed=pose.frames[self.machine.bed];head=pose.frames[self.machine.tool]
                q=self.q.copy();q[:3]=transform_points(bed,point)-head[:3,:3]@np.asarray(self.machine.tcp)
                if np.all(q>=self.kinematics.minimum) and np.all(q<=self.kinematics.maximum):
                    held=self.kinematics.forward(q);target=transform_points(bed,point)
                    error=angle(held.up,bed[:3,:3]@normal)
                    candidate=Candidate(held,pose_quality(self.kinematics,held,target,self.q),
                        float(np.linalg.norm(held.tip-target)),error,0.,False,True,True)
                    if error<=limit+1e-7 and ideal_geometry(candidate):yield [candidate],'quality_fallback'
            if search is not None:search['preferred_tried']=True
            for c,selected in self._preferred_clearance_candidates(point,normal,tangent,rotary,'quality_fallback',deposition=True):
                yield [c],selected
            yield from self._normal_clearance_groups(point,normal,tangent,
                rotary and not self.settings.allow_planar_fallback,'quality_fallback',
                limit=limit,minimum=self.settings.orientation_tolerance)
            return
        held_candidate = None
        if (self.settings.instruction_shortcut_version >= 4 and self.kinematics.wrist_sequence
                and (not rotary or self.settings.allow_planar_fallback)
                and (not self._field_active or self.settings.instruction_shortcut_version>=5)):
            from .kinematics import Candidate
            pose = self.kinematics.forward(self.q)
            bed, head = pose.frames[self.machine.bed], pose.frames[self.machine.tool]
            q = self.q.copy()
            q[:3] = transform_points(bed, point)-head[:3,:3] @ np.asarray(self.machine.tcp)
            tilts = [6+i for i, axis in enumerate(self.kinematics.wrist_sequence) if axis != 'Z']
            if np.all(q[[3,4,*tilts]] == 0):
                q[2] = point[2]-self.machine.tcp[2]
            if np.all(q >= self.kinematics.minimum) and np.all(q <= self.kinematics.maximum):
                held = self.kinematics.forward(q)
                error = angle(held.up, bed[:3,:3] @ normal)
                if np.isfinite(error):
                    target = transform_points(bed, point)
                    held_candidate = Candidate(held, pose_quality(self.kinematics, held, target, self.q),
                                               float(np.linalg.norm(held.tip-target)), error, 0., False, True,
                                               error>self.settings.orientation_tolerance)
                    if not rotary and held_translation_is_local_optimum(self.kinematics,held_candidate,normal):
                        yield [held_candidate], mode
        # Try a quality-optimal, directly interpolatable local continuation
        # before requesting every remote IK seed. This applies to *arbitrary*
        # configured axes: the kinematics object certifies any affine joints,
        # while numerical searches remain available after failed physical
        # checks. The original support/sweep checks still own acceptance.
        if general_field:
            # The default helper widens a failed local endpoint immediately.
            # Here the caller already has deferred local posture candidates,
            # and performs the original broad search below if none is usable.
            narrow = self._candidates(point, normal, tangent, rotary, expand=False)
        else:
            narrow = self._candidates(point, normal, tangent, rotary)
        current_pose = self.kinematics.forward(self.q)
        current_bed = current_pose.frames[self.machine.bed]
        current_target = transform_points(current_bed, self.current_point)
        previous_quality = pose_quality(self.kinematics, current_pose, current_target, self.q)
        for candidate in narrow:
            # Holding an already accepted nozzle-body posture without making
            # its geometric objectives worse is a legitimate fast continuation.
            # Do not force the optimizer to rediscover equivalent bed/head
            # rotations on *every* 0.8 mm source edge. Both this and an exact
            # quality-zero proposal still require the ordinary swept/support
            # verification in _print_segment before they can be emitted.
            preserves_quality = (candidate.score[0] <= previous_quality[0] + 1e-9 and
                                 candidate.score[1] <= previous_quality[1] + 1e-10 and
                                 candidate.position_error <= 1e-7 and
                                 candidate.orientation_error <= self.settings.orientation_tolerance)
            actual_rotary = bool(np.any(
                np.abs(candidate.pose.q-self.q)[self.kinematics.rotary] > 1e-7))
            if (not candidate.degraded and (general_field or ideal_geometry(candidate) or preserves_quality)
                    and direct(candidate, point)):
                if rotary and not actual_rotary:
                    # This pose may be an excellent escape route but is not a
                    # rotary deposition step. Retain it in the pooled search.
                    continue
                yield [candidate],mode
        if rotary and general_field and self.kinematics.generic_ik.affine_translation_axes:
            # A locally exact rotary endpoint can move the bed and TCP too
            # far in joint space for one short field edge. Propose shorter
            # steps toward that posture when both requested directions still
            # fit the configured cone. Re-place the TCP with the certified
            # affine axes instead of interpolating its endpoint.
            n = unit(normal)
            t = tangent-n*np.dot(n, tangent)
            if np.linalg.norm(t) > 1e-10:
                t = unit(t)
                for candidate in narrow:
                    delta = candidate.pose.q-self.q
                    if candidate.degraded or not np.any(np.abs(delta[self.kinematics.rotary]) > 1e-7):
                        continue
                    for fraction in (.75, .5, .25):
                        self.audit.checkpoint()
                        proposal = self.kinematics.generic_ik.affine_continuation(
                            point, n, t, self.q+fraction*delta, self.settings, rotary=True)
                        if (proposal is not None
                                and np.any(np.abs(proposal.pose.q-self.q)[self.kinematics.rotary] > 1e-7)
                                and direct(proposal, point)):
                            target = transform_points(proposal.pose.frames[self.machine.bed], point)
                            proposal.score = pose_quality(self.kinematics, proposal.pose, target, self.q)
                            yield [proposal], mode
        aligned = None
        if rotary and general_field and self.settings.allow_planar_fallback:
            # Keep the requested field normal when only tangent tracking
            # prevents a small, continuous deposition move. A nearby
            # free-heading pose can preserve the bead normal even where a
            # remote exact-tangent endpoint would require a retract.
            local = self.kinematics.generic_ik
            held = local.affine_continuation(point, normal, tangent, self.q, self.settings)
            if held is not None and direct(held, point):
                yield [held], 'planar_fallback'
            aligned = local.rotary_orientation_continuation(
                point, normal, tangent, self.q, self.settings, rotary=False)
            if (aligned is not None
                    and (held is None or not np.array_equal(held.pose.q, aligned.pose.q))
                    and direct(aligned, point)):
                yield [aligned], 'planar_fallback'
            # If the preceding checked bead already required a normal
            # adjustment, reuse it early only while the error is nonincreasing
            # and the bead-height correction can preserve its projected height.
            # The ordinary physical checks still govern the move.
            for option in adjusted_continuations:
                if direct(option, point):
                    yield [option], 'quality_fallback'
        if high_normal_error is not None:
            # A short edge can be too short for the complete reorientation.
            # Recover some normal fidelity while keeping the executed TCP
            # on its accepted offset. Normal-only recovery on a rotary path
            # is restricted to profiles that permit free-heading fallback.
            recoverable = narrow if aligned is None else [aligned]
            for option in self._field_normal_recovery(point, normal, tangent, high_normal_error,
                                                      recoverable[:1]):
                selected = ('quality_fallback' if option.degraded
                            else 'planar_fallback' if rotary else mode)
                yield [option], selected
        from .normal_clearance import rigid_tool_normal_obstruction
        nominal_blocked = (getattr(self,'_verify_prefix',None) is None and not getattr(self.kinematics,'wrist_sequence',None) and
                           rigid_tool_normal_obstruction(self.kinematics,self.world,point,normal,self.settings.orientation_tolerance))
        if nominal_blocked and search is not None:
            search.setdefault('collision_edges',set()).add((self.current_point.tobytes(),np.asarray(point).tobytes()))
        if (general_field and self.settings.fast_slicing and not nominal_blocked
                and self.kinematics.generic_ik.affine_translation_axes):
            # Probe distant orientation seeds with the cheaper declared-axis
            # decomposition. Only an ordinarily checked direct motion can
            # finish here. The complete nonlinear pool remains the fallback.
            from .search_frontier import prioritized_affine_frontier
            seed_proposals=self.kinematics.affine_seed_candidates(
                point,normal,tangent,self.q,self.settings,self.audit,rotary)
            for option in prioritized_affine_frontier(seed_proposals,self.audit,
                    lambda c:direct(c,point)):
                yield [option],mode
        if (general_field and self.settings.fast_slicing and not nominal_blocked
                and getattr(self,'_verify_prefix',None) is None and self.settings.ik_seeds>=3):
            # Reuse the accepted joint branch only as a seed. No collision,
            # support, or source interpolation decision carries over.
            from .search_frontier import extrapolated_branch
            branch=extrapolated_branch(self.plan.instructions,self.q,point,
                self.kinematics.minimum,self.kinematics.maximum)
            from .search_frontier import prioritized_affine_frontier
            probes=self.kinematics.prioritized_numeric_probes(point,normal,tangent,self.q,self.settings,self.audit,rotary,branch)
            for option in prioritized_affine_frontier(probes,self.audit,lambda c:direct(c,point),
                    seconds=min(.25,self.settings.segment_time_limit*.02),lower_bound_only=True):
                self.plan.stats['adaptive_ik_proposals']=self.plan.stats.get('adaptive_ik_proposals',0)+1
                yield [option],mode
        # The expanded families are still needed when checked interpolation,
        # collision, or support rejects a local continuation.
        pooled=[(c,mode) for c in narrow]
        pooled.extend((c,mode) for c in self._candidates(point,normal,tangent,rotary,broad=True))
        # Deferred held-posture candidates remain fully eligible for the
        # ordinary sweep/contact/extrusion proof; they simply cannot preempt
        # the preferred rotary search on curved deposition.
        pooled.extend(deferred_affine)
        if rotary and self.settings.allow_planar_fallback:
            pooled.extend((c,'planar_fallback') for c in self._candidates(point,normal,tangent,False,broad=True))
        if held_candidate is not None:
            pooled.append((held_candidate,'quality_fallback' if held_candidate.degraded else 'planar_fallback' if rotary else mode))
        # Equal endpoint joint times below the deposition feed floor cannot
        # shorten this instruction. Compare transform count on those real ties.
        feed_floor=np.linalg.norm(np.asarray(point)-self.current_point)/self.settings.print_speed
        for c,_ in pooled:c.score=(*c.score[:3],max(c.score[3],feed_floor),c.score[4])
        # A low-body-angle pose can have an invalid *interpolated* tool path,
        # even when its endpoint is exact. In the 2026-11-16 failure the first
        # chosen endpoint caused a 10x path-length ratio and subdivision only
        # increased it (eventually 1283x), although a nearby candidate had a
        # measured 1.0x ratio. Check cheap kinematic interpolation first and
        # rank physically usable direct moves ahead of split-only endpoints.
        # Among usable moves the existing print-quality ordering is unchanged.
        # This is only a prefilter: collisions/support are checked below.
        direct_ok = {}
        for candidate, _ in pooled:
            key = np.asarray(candidate.pose.q,dtype=float).tobytes()
            if key not in direct_ok:
                direct_ok[key] = direct(candidate, point)
        from .quality import deposition_mode_rank
        def rank_option(item):
            candidate, selected = item
            changed_rotary = bool(np.any(
                np.abs(candidate.pose.q-self.q)[self.kinematics.rotary] > 1e-7))
            return deposition_mode_rank(candidate, selected, rotary,
                                        direct_ok[np.asarray(candidate.pose.q,dtype=float).tobytes()],
                                        executed_rotary=changed_rotary)
        pooled.sort(key=rank_option)
        for c,selected in pooled:
            if ideal_geometry(c) and not c.degraded:yield [c],selected
        if self._curve is not None and search is not None:
            if search.get('arc_proof'):
                return
            if search.get('offer_arc_split'):
                yield [], 'arc_subdivision'
        if compensated is not None:yield [compensated],'quality_fallback'
        available=[(c,selected) for c,selected in pooled if not ideal_geometry(c) or c.degraded]
        if search is None or not search.get('preferred_tried'):
            if search is not None:search['preferred_tried']=True
            for c,selected in self._preferred_clearance_candidates(point,normal,tangent,rotary,mode,deposition=True):yield [c],selected
        for c,selected in sorted(available,key=rank_option):yield [c],selected
        if self.kinematics.wrist_sequence:
            # Heading and the ordinary fidelity cone retain priority over
            # explicitly permitted part-normal degradation. Each yielded pose
            # still needs an actual swept and supported deposition motion.
            yield from self._bounded_normal_clearance_groups(point,normal,tangent,rotary,mode)
            if rotary and self.settings.allow_planar_fallback:
                yield from self._bounded_normal_clearance_groups(point,normal,tangent,False,'planar_fallback')
            from .quality import normal_quality_limit
            constrained=rotary and not self.settings.allow_planar_fallback
            # Analytic wrist rings enumerate legal local tilts directly.  Use
            # them before the expensive generic numerical fallback so the
            # bounded edge budget is not consumed by redundant exact-normal
            # seeds when a nearby tilted wrist posture is already usable.
            yield from self._normal_clearance_groups(point,normal,tangent,constrained,'quality_fallback',
                      limit=normal_quality_limit(self.settings),minimum=self.settings.orientation_tolerance)
            if rotary and self.settings.allow_planar_fallback:
                # Keep tangent-aligned quality fallback available after the
                # free-heading full cone; arm clearance can be roll-sensitive.
                yield from self._normal_clearance_groups(point,normal,tangent,True,'quality_fallback',
                      limit=normal_quality_limit(self.settings),minimum=self.settings.orientation_tolerance)
            yield self._optional_numerical_candidates(point,normal,tangent,rotary),mode
        else:
            if search is not None:
                key=(self.current_point.tobytes(),np.asarray(point).tobytes())
                trials=search.setdefault('collision_posture_trials',set())
                if (self._curve is None and key in search.get('collision_edges',())
                        and key not in trials and len(trials)<4):
                    trials.add(key)
                    from .clearance_recovery import local_clearance_candidates
                    with self.audit.optional_search_deadline(min(3.,self.settings.segment_time_limit*.2)):
                        local=local_clearance_candidates(self.kinematics,self.world,self.settings,self.audit,
                            self.q,point,normal,tangent,strict_heading=rotary and not self.settings.allow_planar_fallback,
                            start=self.current_point)
                    self.audit.checkpoint()
                    if local:
                        self.audit.emit('local_collision_recovery','Trying TCP-projected nearby joint postures',data={'candidates':len(local),'point':point})
                        yield local,'quality_fallback'
            from .deposition_routes import target_candidates
            yield from target_candidates(self, point, normal, tangent, rotary and not self.settings.allow_planar_fallback,
                                         deposition=True)
            yield self._optional_numerical_candidates(point,normal,tangent,rotary),mode
            if rotary and self.settings.fast_slicing and self.settings.allow_planar_fallback:
                yield self._optional_numerical_candidates(point,normal,tangent,False),'planar_fallback'

    def _bounded_normal_clearance_groups(self, point, normal, tangent, rotary, mode):
        """Keep strict-normal ring exploration from starving quality fallback.

        These are bounded search-guidance slices only: a yielded group is
        produced by the unchanged `_normal_clearance_groups`; expiry ends
        this optional family candidate, not the enclosing segment.  The
        existing quality-fallback ring call follows with most of the edge
        allowance retained for the checked deposition candidate.
        """
        remaining=(self.audit.remaining_deadline()
                   if hasattr(self.audit,'remaining_deadline') else None)
        if remaining is None:
            yield from self._normal_clearance_groups(point,normal,tangent,rotary,mode)
            return
        share=max(.25,min(3.,remaining*.03))
        iterator=self._normal_clearance_groups(point,normal,tangent,rotary,mode)
        started=time.monotonic()
        while True:
            left=share-(time.monotonic()-started)
            if left<=0.:
                self.audit.checkpoint()
                return
            # Never let the optional slice extend an almost-expired enclosing
            # deadline.  The floor share (.25 s) can exceed a tiny remaining
            # parent allowance; cap it from the current enclosing remainder.
            current=(self.audit.remaining_deadline()
                     if hasattr(self.audit,'remaining_deadline') else None)
            if current is not None:left=min(left,current)
            if left<=0.:
                self.audit.checkpoint()
                return
            try:
                with self.audit.deadline(left,point=point,
                                         chunk=self._context.get('chunk'),
                                         layer=self._context.get('layer')):
                    group=next(iterator)
            except StopIteration:
                return
            except PlanningError as exc:
                if exc.code!='SEGMENT_TIME_LIMIT':raise
                self.audit.checkpoint()
                return
            yield group

    def _can_refine_source_edge(self, length, depth):
        """Refine only while a half-edge resolves new physical information.

        This is a search-resolution bound, never a rule to discard a source
        edge: even smaller ORIGINAL edges must be executed or reported failed.
        """
        from .local_motion import can_refine_source_edge
        # A length-relative accuracy cap must not also shrink the physical
        # refinement resolution, which otherwise recursively chases itself.
        return can_refine_source_edge(length,depth,self.support.spacing,
                                      getattr(self.world,'settings',self.settings))

    def _local_contact_continuations(self, point, normal, tangent, rotary):
        """Exact-TCP local proposals independent of affine/Cartesian topology.

        Preserve a previously accepted TCP offset instead of snapping back to
        the nominal point on a sub-resolution edge. Try both the nominal and
        carried-offset targets; actual golden ranking uses the nominal target.
        """
        from .kinematics import Candidate
        from .quality import pose_quality,candidate_quality
        kin=self.kinematics;ik=kin.generic_ik
        if rotary and not self.settings.allow_planar_fallback:return []
        offset=self._actual_point()-self.current_point
        if np.linalg.norm(offset)>self.settings.position_tolerance+1e-9:return []
        start=kin.forward(self.q);bed=start.frames[self.machine.bed]
        held=bed[:3,:3].T@start.up
        result=[]
        targets=[np.asarray(point)+offset]
        if np.linalg.norm(offset)>1e-9:targets.append(np.asarray(point))
        for target in targets:
            self.audit.checkpoint()
            # Certified affine correction is the cheapest exact case. All
            # other declared chains use the same generic TCP projector.
            affine=ik.affine_continuation(target,held,tangent,self.q,self.settings)
            pose=affine.pose if affine is not None and affine.position_error<=1e-8 else ik.project_tcp(target,self.q,self.audit)
            if pose is None:continue
            matrix=pose.frames[self.machine.bed]
            nominal=transform_points(matrix,point)
            distance=float(np.linalg.norm(pose.tip-nominal))
            if distance>self.settings.position_tolerance+1e-9:continue
            error=angle(pose.up,matrix[:3,:3]@normal)
            degraded=error>self.settings.orientation_tolerance+1e-7
            c=Candidate(pose,pose_quality(kin,pose,nominal,self.q),distance,error,0.,False,True,degraded)
            if not self._candidate_direct_interpolation_ok(c,point):continue
            result.append((c,'quality_fallback' if degraded else 'planar_fallback' if rotary else 'conventional'))
        return sorted(result,key=lambda item:candidate_quality(item[0]))

    def _print_segment(self, point, normal, tangent, rotary, extrusion, depth, budget):
        if not getattr(self.settings,'segment_position_tolerance_factor',0.):
            return self._print_segment_with_budget(point, normal, tangent, rotary, extrusion, depth, budget)
        from .position_budget import position_budget
        length = (circle_length(self.current_point, point, self._curve) if self._curve is not None
                  else float(np.linalg.norm(point-self.current_point)))
        with position_budget(self, length):
            return self._print_segment_with_budget(point, normal, tangent, rotary, extrusion, depth, budget)

    @timed('deposition.segment_search')
    def _print_segment_with_budget(self, point, normal, tangent, rotary, extrusion, depth, budget):
        from .position_budget import trace_limit, length_ok
        if hasattr(self.audit,'record_segment_geometry'):
            self.audit.record_segment_geometry(self.current_point, point, normal, tangent,
                                               depth, budget['remaining'])
        self.audit.checkpoint()
        budget["remaining"] -= 1
        if budget["remaining"] < 0:
            raise PlanningError("SEGMENT_WORK_LIMIT", "Source-segment subdivision exhausted its work budget", point=point, depth=depth, work_limit=self.settings.segment_work_limit)
        # A fallback is a decision for this contour's instruction set. Retrying
        # the rejected tangent at every microscopic child can trigger
        # exponential rotary/fallback subdivision.
        requested_rotary = bool(rotary)
        if budget.get('coherent_endpoint') is None and not getattr(self,'_prefer_bed_yaw',False):
            rotary = rotary and not self._contour_fallback
        self.audit.set_state("current_subsegment", {"point": point, "normal": normal, "tangent": tangent, "rotary": rotary, "depth": depth, "remaining_work": budget["remaining"]})
        start_point = self.current_point.copy()
        length = float(np.linalg.norm(point-start_point))
        expected_length = circle_length(start_point, point, self._curve) if self._curve is not None else length
        fractions = np.array([.25, .5, .75])
        arc = circle_interpolator(start_point, point, self._curve) if self._curve is not None else None
        expected_quarters = (tuple(map(arc, fractions))
                             if self._curve is not None else tuple(start_point+fractions[:,None]*(point-start_point)))
        actual_start = None
        inherited_split, inherited_support_error, rejected_contact_keys, colliding_endpoints = (
            budget.pop('edge_fallback', (None, None, set(), set())))
        deferred_split = None
        rejected_support = None
        from .failure_reasons import ReasonCounts
        # Collect predicates across retries of this particular source edge,
        # not successful earlier deposition edges.
        failure_key = (start_point.tobytes(), np.asarray(point).tobytes())
        reasons = budget.setdefault('edge_failure_reasons', {}).setdefault(failure_key, ReasonCounts())
        alignment_support_rejected = False
        from .quality import normal_quality_limit
        quality_limit=normal_quality_limit(self.settings)
        # Optional flank finishing is only a valid alternative if the actual
        # relative nozzle frame follows its requested bead orientation. This
        # does not restrict the unchanged ordinary wall recovery.
        if getattr(self,'_facet_finish_trial',False):
            quality_limit=min(quality_limit,self.settings.orientation_tolerance)
        source_start_normal=(self._target_start_normal.copy() if self._target_start_normal is not None
                             else np.asarray(normal).copy())
        # The first viable geometric split gets a bounded reserve, but short
        # support failures never create such a split in the first place.
        split_search_started=None
        def source_split(mode):
            midpoint=expected_quarters[1] if arc is not None else (start_point+point)/2
            blend=source_start_normal+normal
            middle_normal=unit(blend) if np.linalg.norm(blend)>1e-8 else normal
            pose=self.kinematics.forward(self.q)
            first_tangent=pose.frames[self.machine.bed][:3,:3].T@pose.frames[self.machine.tool][:3,:3]@self.kinematics.tool_tangent
            middle_tangent=subdivision_tangent(self._curve, midpoint, first_tangent, tangent)
            return midpoint,middle_normal,middle_tangent,mode

        def split_allowance():
            # Deeper subdivisions get a smaller optional search reserve so
            # the bounded tree reaches and executes its leaves.
            return max(.25, self.settings.segment_time_limit*.15/(2**max(0, depth)))

        def note_split(mode):
            nonlocal deferred_split, split_search_started
            if deferred_split is None:
                deferred_split = source_split(mode)
            if split_search_started is None:
                split_search_started = time.monotonic()

        def split_expired():
            return (deferred_split is not None and split_search_started is not None
                    and time.monotonic()-split_search_started > split_allowance())

        def split_remaining():
            if split_search_started is None:
                return split_allowance()
            return max(0., split_allowance()-(time.monotonic()-split_search_started))

        def local_collision_key():
            return (start_point.tobytes(), np.asarray(point).tobytes())

        def local_collision_due():
            # Near the end of the bounded segment allowance, a wrist machine
            # can still be enumerating long discrete normal-clearance rings
            # after endpoint collisions. Reserve the last fifth of the
            # allowance for the existing bounded local joint/TCP recovery
            # instead of timing out before that recovery family is reached.
            if depth > 2 or self._curve is not None:
                return False
            key = local_collision_key()
            if key not in budget.get('collision_edges', ()):
                return False
            trials = budget.setdefault('collision_posture_trials', set())
            if key in trials or len(trials) >= 4:
                return False
            remaining = self.audit.remaining_deadline() if hasattr(self.audit, 'remaining_deadline') else None
            return remaining is not None and remaining <= max(1., self.settings.segment_time_limit * .2)

        def spatial_options():
            trials = budget.setdefault('spatial_trials', set())
            key = (start_point.tobytes(), np.asarray(point).tobytes(), self.q.tobytes())
            if budget.get('spatial_attempted') or key in trials or len(trials)>=4:
                return []
            trials.add(key)
            options = self._spatial_contact_candidates(np.asarray(point), np.asarray(normal),
                                                       np.asarray(tangent), source_start_normal)
            if options:
                self.audit.emit('position_clearance','Trying checked access within the existing TCP positional fidelity',
                                data={'position_error_mm':options[0].position_error, 'depth':depth})
            return options

        def try_aligned(candidate,selected_mode):
            nonlocal alignment_support_rejected
            if budget.get('fixed_contour_only') or budget.get('arc_proof'):return False
            # Full joint endpoints, source endpoint and accepted start state
            # define the hypothesis. Different bounded TCP offsets must not
            # be treated as the same unsupported posture.
            key=(self.q.tobytes(),np.asarray(candidate.pose.q).tobytes(),np.asarray(point).tobytes())
            tried=budget.setdefault('alignment_trials',set())
            if key in tried:return False
            tried.add(key)
            allowance=max(0.,self.settings.segment_time_limit*.35-budget.get('alignment_seconds',0.))
            if allowance<=0.:return False
            began=time.monotonic()
            try:
                with self.audit.optional_search_deadline(allowance):
                    aligned=self._align_clearance_pose(candidate,start_point,source_start_normal,quality_limit,point,np.asarray(normal),
                                                       support_cache=budget.setdefault('alignment_support_cache',{}))
            except PlanningError as exc:
                if exc.code in ('UNSUPPORTED_MOTION','UNSUPPORTED_DEPOSITION'):
                    alignment_support_rejected = True
                    return False
                if exc.code!='SEGMENT_TIME_LIMIT':raise
                self.audit.checkpoint();return False
            finally:
                budget['alignment_seconds']=budget.get('alignment_seconds',0.)+time.monotonic()-began
            if not aligned:return False
            if selected_mode=='planar_fallback' and not self._contour_fallback:
                self._fallback('Reoriented without extrusion for a checked clearance pose')
            self.audit.emit('clearance_alignment','Reoriented at the previous deposition point for a checked supported joint trace',
                            data={'point':start_point,'normal_error_degrees':candidate.orientation_error})
            budget['forced_options']=[candidate];budget['forced_mode']=selected_mode
            return True
        forced=budget.pop('forced_options',None)
        groups=([(forced,budget.pop('forced_mode','quality_fallback'))] if forced is not None else
                self._deposition_candidate_groups(point, normal, tangent, rotary, budget))
        coherent = budget.pop('coherent_endpoint', None)
        if coherent is not None:
            def coherent_first(ordinary):
                if rotary and getattr(self,'_prefer_bed_yaw',False):
                    from .rotary_heading import deposition_candidates
                    for candidate in deposition_candidates(self,point,normal,tangent):
                        yield [candidate],'rotary'
                yield [coherent], 'planar_fallback'
                # The checked held proposal failed: reopen the entire rotary
                # family without leaving the source-edge budget.
                self._contour_fallback = False
                yield from ordinary
            groups = coherent_first(groups)
        preferred = budget.pop('preferred_endpoint', None)
        if preferred is not None:
            groups = chain([([preferred], 'rotary')], groups)
        # A varying normal anywhere on a contour used to disable the bed-turn
        # family everywhere, and sticky fallback could suppress it even when
        # the next edge admits a valid upright turn. Reopen that *local* family
        # before conventional continuation, without reopening broad IK search.
        if (self._curve is None and self._field_active
                and forced is None and preferred is None):
            from .rotary_heading import local_bed_turn_candidates
            local_turns = (([c], 'rotary') for c in local_bed_turn_candidates(
                self,point,normal,tangent,rotary=requested_rotary))
            groups = chain(local_turns,groups)
        if (self._curve is not None and depth == 0 and forced is None
                and not budget.get('fixed_contour_only') and not budget.get('arc_trial_used')
                and self.settings.instruction_shortcut_version >= 5):
            budget['offer_arc_split'] = True
        local_probe_families=0
        group_iterator=iter(groups)
        while True:
            if local_collision_due():
                break
            try:
                if deferred_split is None:
                    options,group_mode=next(group_iterator)
                else:
                    with self.audit.rotary_search_deadline():
                        options,group_mode=next(group_iterator)
            except StopIteration:break
            except PlanningError as exc:
                if exc.code!='SEGMENT_TIME_LIMIT' or deferred_split is None:raise
                self.audit.checkpoint()
                break
            if group_mode == 'arc_subdivision':
                if depth == 0 and deferred_split is not None and not budget.get('arc_trial_used'):
                    from .deposition_recovery import try_arc_subdivision
                    budget['arc_trial_used'] = True
                    if try_arc_subdivision(self, deferred_split, point, normal, tangent,
                                           rotary, extrusion, budget):
                        return
                continue
            deferred_alignment = deque()
            attempts = deque((candidate, True, group_mode, True) for candidate in options)
            while attempts or deferred_alignment:
                candidate, first_attempt, selected_mode, allow_local = (attempts.popleft() if attempts else deferred_alignment.popleft())
                q = candidate.pose.q
                contact_key=(self.q.tobytes(),q.tobytes())
                chord_key=(start_point.tobytes(),np.asarray(point,dtype=float).tobytes(),*contact_key)
                if chord_key in budget.setdefault('exact_chord_rejections',set()):
                    self.plan.stats['exact_chord_reuses']=self.plan.stats.get('exact_chord_reuses',0)+1
                    continue
                if contact_key in rejected_contact_keys:
                    self.plan.stats['identical_motion_support_reuses']=self.plan.stats.get('identical_motion_support_reuses',0)+1
                    continue
                if deferred_split is not None:
                    if split_search_started is None:split_search_started=time.monotonic()
                    if split_expired():break
                if candidate.endpoint_key is not None and candidate.endpoint_key in colliding_endpoints:
                    self.plan.stats['equivalent_collision_rejections']=self.plan.stats.get('equivalent_collision_rejections',0)+1
                    continue
                # Repeated families and recursive retries can propose the same
                # endpoint. A collision result is independent of the approach,
                # but only while the deposited material is unchanged.
                endpoint_state = None
                if hasattr(self.world,'centers') and hasattr(self.support,'beads'):
                    endpoint_state=(np.asarray(point,dtype=float).tobytes(),
                                    np.asarray(q,dtype=float).tobytes(),
                                    len(self.world.centers),len(self.support.beads))
                    if endpoint_state in budget.setdefault('exact_endpoint_rejections',set()):
                        self.plan.stats['exact_endpoint_reuses']=self.plan.stats.get('exact_endpoint_reuses',0)+1
                        continue
                # The endpoint precheck and the final swept sample use the
                # same immutable FK pose and contact. A cleared sphere prefix
                # can be shared through the existing append-only sweep cache.
                endpoint_collision = (self.world._check_swept_pose(candidate.pose,point)
                                      if self.settings.instruction_shortcut_version>=5 else None)
                if endpoint_collision is not None and not endpoint_collision.clear:
                    reasons.add('DEPOSITION_ENDPOINT_COLLISION', pair=endpoint_collision.pair, reason=endpoint_collision.reason)
                    budget.setdefault('collision_edges',set()).add((start_point.tobytes(),np.asarray(point).tobytes()))
                    # Every swept route includes its endpoint. No amount of
                    # interpolation subdivision can make a colliding endpoint
                    # valid; reject it before inspecting the entire sweep.
                    self.audit.emit('deposition_endpoint_rejected','Rejected colliding deposition endpoint',level='DEBUG',
                                    data={'reason':endpoint_collision.reason,'pair':endpoint_collision.pair,'point':point,'q':q})
                    if candidate.endpoint_key is not None:colliding_endpoints.add(candidate.endpoint_key)
                    if endpoint_state is not None:budget['exact_endpoint_rejections'].add(endpoint_state)
                    continue
                # Firmware linearly interpolates JOINTS. Check the resulting
                # relative TCP curve, rather than assuming Cartesian linearity.
                error = 0.0
                samples = [] if self.settings.instruction_math else None
                if actual_start is None:
                    actual_start = self._actual_point()
                end_pose=candidate.pose
                actual_end=rigid_inverse_point(end_pose.frames[self.machine.bed],end_pose.tip)
                if length<=PATH_POSITION_EPSILON:continue
                chord_minimum=float(np.linalg.norm(actual_end-actual_start))
                if chord_minimum>1.05*expected_length+1e-10:
                    # Every continuous executed trace is at least its endpoint
                    # chord. Air reorientation at the same actual TCP cannot
                    # repair this violation. Try another endpoint (including
                    # checked bounded compensation) before spending on routes.
                    budget['exact_chord_rejections'].add(chord_key)
                    self.plan.stats['endpoint_length_rejections']=self.plan.stats.get('endpoint_length_rejections',0)+1
                    self.audit.emit('deposition_chord_rejected','Endpoint chord already exceeds the permitted source-motion length',
                                    level='DEBUG',data={'minimum_length_mm':chord_minimum,'source_length_mm':expected_length})
                    continue
                if samples is None and getattr(self.kinematics, '_head_euler_apply', None) is not None:
                    q0l = self.q.tolist()
                    q1l = np.asarray(q, dtype=float).tolist()
                    pt_fn = self.kinematics.part_point_scalar
                    asx, asy, asz = float(actual_start[0]), float(actual_start[1]), float(actual_start[2])
                    aex, aey, aez = float(actual_end[0]), float(actual_end[1]), float(actual_end[2])
                    dsx, dsy, dsz = asx - float(start_point[0]), asy - float(start_point[1]), asz - float(start_point[2])
                    dex, dey, dez = aex - float(point[0]), aey - float(point[1]), aez - float(point[2])
                    error = math.sqrt(max(dsx*dsx + dsy*dsy + dsz*dsz, dex*dex + dey*dey + dez*dez))
                    a1x, a1y, a1z = pt_fn((
                        q0l[0]+0.25*(q1l[0]-q0l[0]), q0l[1]+0.25*(q1l[1]-q0l[1]), q0l[2]+0.25*(q1l[2]-q0l[2]),
                        q0l[3]+0.25*(q1l[3]-q0l[3]), q0l[4]+0.25*(q1l[4]-q0l[4]), q0l[5]+0.25*(q1l[5]-q0l[5]),
                        q0l[6]+0.25*(q1l[6]-q0l[6]), q0l[7]+0.25*(q1l[7]-q0l[7]), q0l[8]+0.25*(q1l[8]-q0l[8]),
                    ))
                    amx, amy, amz = pt_fn((
                        0.5*(q0l[0]+q1l[0]), 0.5*(q0l[1]+q1l[1]), 0.5*(q0l[2]+q1l[2]),
                        0.5*(q0l[3]+q1l[3]), 0.5*(q0l[4]+q1l[4]), 0.5*(q0l[5]+q1l[5]),
                        0.5*(q0l[6]+q1l[6]), 0.5*(q0l[7]+q1l[7]), 0.5*(q0l[8]+q1l[8]),
                    ))
                    a3x, a3y, a3z = pt_fn((
                        q0l[0]+0.75*(q1l[0]-q0l[0]), q0l[1]+0.75*(q1l[1]-q0l[1]), q0l[2]+0.75*(q1l[2]-q0l[2]),
                        q0l[3]+0.75*(q1l[3]-q0l[3]), q0l[4]+0.75*(q1l[4]-q0l[4]), q0l[5]+0.75*(q1l[5]-q0l[5]),
                        q0l[6]+0.75*(q1l[6]-q0l[6]), q0l[7]+0.75*(q1l[7]-q0l[7]), q0l[8]+0.75*(q1l[8]-q0l[8]),
                    ))
                    e1, em, e3 = expected_quarters
                    d1 = (a1x-float(e1[0]))**2 + (a1y-float(e1[1]))**2 + (a1z-float(e1[2]))**2
                    dm = (amx-float(em[0]))**2 + (amy-float(em[1]))**2 + (amz-float(em[2]))**2
                    d3 = (a3x-float(e3[0]))**2 + (a3y-float(e3[1]))**2 + (a3z-float(e3[2]))**2
                    error = max(error, math.sqrt(max(d1, dm, d3)))
                    coarse_length = (
                        math.sqrt((a1x-asx)**2 + (a1y-asy)**2 + (a1z-asz)**2)
                        + math.sqrt((amx-a1x)**2 + (amy-a1y)**2 + (amz-a1z)**2)
                        + math.sqrt((a3x-amx)**2 + (a3y-amy)**2 + (a3z-amz)**2)
                        + math.sqrt((aex-a3x)**2 + (aey-a3y)**2 + (aez-a3z)**2)
                    )
                else:
                    trace = [actual_start]
                    error=max(float(np.linalg.norm(actual_start-start_point)),float(np.linalg.norm(actual_end-point)))
                    interpolated, _ = self.kinematics.part_poses(self.q+(q-self.q)*fractions[:, None])
                    for t, actual, expected in zip(fractions, interpolated, expected_quarters):
                        deviation = float(np.linalg.norm(actual-expected))
                        trace.append(actual)
                        error = max(error, deviation)
                        if samples is not None:
                            samples.append({"u": t, "expected": expected, "tcp_part": actual, "error_mm": deviation})
                    trace.append(actual_end)
                    coarse_length = float(np.linalg.norm(np.diff(trace, axis=0), axis=1).sum())
                length_ratio = coarse_length/max(expected_length, PATH_POSITION_EPSILON)
                self.audit.emit("interpolation", "Checked joint interpolation against part-space segment", level="DEBUG", data={"error": error, "length_ratio": length_ratio, "depth": depth, "remaining_work": budget["remaining"]}, math={"q_start": self.q, "q_end": q, "point_start": start_point, "point_end": point, "tolerance": self.settings.chord_tolerance+self.settings.position_tolerance})
                needs_alignment = not length_ok(self.settings, length_ratio) or error > trace_limit(self.settings, self.settings.chord_tolerance+self.settings.position_tolerance)
                if first_attempt and len(options) > 1 and needs_alignment:
                    deferred_alignment.append((candidate,False,selected_mode,allow_local))
                    continue
                # A remote endpoint can be geometrically excellent but its
                # joint chord impossible on this bead. Before spending time
                # on a travel detour, propose partial, exact-TCP motion. No
                # candidate is committed without the normal physical proof.
                if (needs_alignment and allow_local and self._field_active
                        and self._curve is None and local_probe_families<3
                        and self.settings.instruction_shortcut_version>=5):
                    local_probe_families+=1
                    proposals=self._short_field_candidates(candidate,point,normal,tangent,rotary)
                    if proposals:
                        self.audit.emit('short_field_backtrack','Trying directly interpolatable partial orientation changes before clearance travel',level='DEBUG',data={'candidates':len(proposals),'source_length_mm':expected_length})
                        attempts.appendleft((candidate,False,selected_mode,False))
                        for proposal,proposal_mode in reversed(proposals):
                            attempts.appendleft((proposal,False,proposal_mode,False))
                        continue
                if self.settings.instruction_shortcut_version>=5 and needs_alignment:
                    # The proposed aligned joints, sampled FK normals and
                    # commanded bead height determine support. An affine TCP
                    # seed alone does not certify that trace or its contact.
                    alignment_support_rejected = False
                    if try_aligned(candidate,selected_mode):
                        return self._print_segment(point,normal,tangent,rotary,extrusion,depth,budget)
                    if alignment_support_rejected:
                        if (deferred_split is None and self._supported_path is not None
                                and self._can_refine_source_edge(expected_length,depth)):
                            note_split(selected_mode)
                        continue
                if length_ratio > 1.05 and rotary and selected_mode == "rotary" and not budget.get('aligned'):
                    start_pose = self.kinematics.forward(self.q)
                    start_normal = start_pose.frames[self.machine.bed][:3, :3].T @ start_pose.up
                    if angle(start_normal, normal) < .001:
                        budget['aligned'] = True
                        reserve_fallback = self.settings.allow_planar_fallback and self._verify_prefix is None
                        try:
                            if reserve_fallback:
                                with self.audit.rotary_search_deadline():
                                    self.travel_to(start_point, start_normal, tangent, True)
                            else:
                                self.travel_to(start_point, start_normal, tangent, True)
                        except PlanningError as exc:
                            if exc.code == "SEGMENT_TIME_LIMIT" and reserve_fallback:
                                self.audit.checkpoint()
                                self._fallback("Rotary alignment reached its search limit. Trying conventional motion.")
                                return self._print_segment(point, normal, tangent, False, extrusion, depth, budget)
                            if exc.code not in ('NO_ARRIVAL_ROUTE', 'BUILD_DIRECTION_UNREACHABLE'):
                                raise
                        else:
                            self.audit.emit('rotary_alignment', 'Aligned rotary axes without extrusion before a short deposition move',
                                            data={'previous_motion_length_ratio': length_ratio, 'point': start_point})
                            return self._print_segment(point, normal, tangent, rotary, extrusion, depth, budget)
                geometric_limit=(max(0.,self.settings.chord_tolerance-self._curve['fit_error_mm'])
                                 if self._curve is not None else self.settings.chord_tolerance+self.settings.position_tolerance)
                geometric_limit=trace_limit(self.settings,geometric_limit)
                actual_points=actual_normals=None
                if arc is not None and not (np.isfinite(error) and np.isfinite(geometric_limit)):
                    continue
                if self._curve is not None and error<=geometric_limit:
                    actual_points,actual_normals=self._motion_trace(q,point)
                    expected_points=np.asarray([arc(u) for u in np.linspace(0,1,len(actual_points))])
                    error=max(error,float(np.linalg.norm(actual_points-expected_points,axis=1).max()))
                if error > geometric_limit or not length_ok(self.settings,length_ratio):
                    if not self._can_refine_source_edge(expected_length,depth):
                        continue
                    midpoint, middle_normal, middle_tangent, _ = source_split(selected_mode)
                    if self.settings.instruction_shortcut_version >= 5:
                        # Endpoint quality alone does not make its joint-space
                        # interpolation viable. Exhaust direct alternatives
                        # before committing partial material to a split tree.
                        if deferred_split is None:
                            deferred_split = (midpoint, middle_normal, middle_tangent, selected_mode)
                            if split_search_started is None:
                                split_search_started = time.monotonic()
                        continue
                    if selected_mode == "planar_fallback" and not self._contour_fallback:
                        self._fallback("Subdividing the segment with conventional motion after rotary search")
                    with self.audit.split_deadline(reserve=max(.25, self.settings.segment_time_limit*.02)):
                        self._print_segment(midpoint, middle_normal, middle_tangent, rotary, extrusion/2, depth+1, budget)
                    self._print_segment(point, normal, tangent, rotary, extrusion/2, depth+1, budget)
                    return
                contact=arc if arc is not None else np.array([start_point,point])
                if actual_points is None:actual_points, actual_normals = self._motion_trace(q, point)
                count = len(actual_points)
                u=np.linspace(0.,1.,count)[:,None]
                if getattr(self.settings,'segment_position_tolerance_factor',0.):
                    # Every surviving arc already checked the same sample grid.
                    desired = expected_points if arc is not None else start_point+u*(point-start_point)
                    if np.linalg.norm(actual_points-desired,axis=1).max()>geometric_limit+1e-10:
                        reasons.add('DEPOSITION_TRACE_POSITION', limit_mm=geometric_limit)
                        continue
                    if not length_ok(self.settings,float(np.linalg.norm(np.diff(actual_points,axis=0),axis=1).sum())/expected_length):
                        reasons.add('DEPOSITION_TRACE_LENGTH')
                        continue
                reference_normals=(1-u)*source_start_normal+u*np.asarray(normal)
                sizes=np.linalg.norm(reference_normals,axis=1)
                if np.any(sizes<1e-8):continue
                reference_normals/=sizes[:,None]
                deviations=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',actual_normals,reference_normals),-1.,1.)))
                maximum_normal_error=float(deviations.max())
                if maximum_normal_error>quality_limit+1e-6:
                    reasons.add('DEPOSITION_TRACE_NORMAL', error_degrees=maximum_normal_error, limit_degrees=quality_limit)
                    continue
                degraded=maximum_normal_error>self.settings.orientation_tolerance+1e-6
                # Preserve the intended layer-normal advance while tilting a
                # bead. Filament volume stays unchanged; width follows V/Lh.
                from .quality import deposition_height
                bead_height=deposition_height(self._layer_thickness,maximum_normal_error) if degraded else self._layer_thickness
                motion_length = float(np.linalg.norm(np.diff(actual_points, axis=0), axis=1).sum())
                if motion_length <= PATH_POSITION_EPSILON:
                    continue
                corrected_extrusion = extrusion*motion_length/expected_length
                try:
                    role=self._context['role']
                    # Non-bridge roles require every trace vertex to contact
                    # earlier material; a bounded real-vertex prescreen rejects
                    # impossible dense traces before full resampling. Passing
                    # traces still run the complete unchanged path and motion
                    # checks below.
                    if role not in ('infill','solid','external') and len(actual_points)>16:
                        indices=np.unique(np.linspace(0,len(actual_points)-1,12,dtype=int))
                        if not self.deposition_support.contacts(actual_points[indices],actual_normals[indices],bead_height).all():
                            raise PlanningError('UNSUPPORTED_DEPOSITION',
                                                'Prescreened commanded trace lacks material support')
                    support_assessment=self._supported_path
                    if support_assessment is None or degraded:
                        from .instruction_shortcuts import ProofAudit
                        trial_audit=ProofAudit(self.audit) if self.settings.instruction_shortcut_version>=5 else self.audit
                        support_assessment = self.deposition_support.check_path(actual_points, actual_normals, bead_height,
                                                role, trial_audit,
                                                {**self._context,'contour':self._path_index,'assessment':'commanded_joint_motion'})
                    self.deposition_support.check_motion(actual_points, actual_normals, bead_height, support_assessment,
                                              role=role, audit=(None if self.settings.instruction_shortcut_version>=5 else self.audit),
                                              context=self._context, contour=self._path_index)
                except PlanningError as exc:
                    if self.settings.instruction_shortcut_version<5 or exc.code not in ('UNSUPPORTED_MOTION','UNSUPPORTED_DEPOSITION'):raise
                    rejected_support=exc
                    # Keep one reason without retaining the exception traceback.
                    budget['last_support_rejection'] = dict(
                        depth=depth, start=start_point.copy(), end=np.asarray(point).copy(),
                        reason=exc.as_reason())
                    rejected_contact_keys.add(contact_key)
                    self.audit.emit('motion_support_rejected','Rejected a joint-motion candidate without material contact',
                                    level='DEBUG',data={'depth':depth,'point':point,'unsupported_samples':exc.details.get('unsupported_samples')})
                    # A direct joint trace can be geometrically faithful yet
                    # unsupported because its intermediate normals vary. A
                    # checked reorientation at the existing bead start can
                    # recover the SAME source edge with a different trace.
                    if try_aligned(candidate,selected_mode):
                        return self._print_segment(point,normal,tangent,rotary,extrusion,depth,budget)
                    if (depth<=12 and self._curve is None
                            and self._context['role']=='wall' and not split_expired()):
                        trials = budget.setdefault('support_stroke_trials', set())
                        key = (start_point.tobytes(), np.asarray(point).tobytes())
                        if key not in trials and len(trials)<12:
                            trials.add(key)
                            constrained = rotary and not self.settings.allow_planar_fallback
                            options = self._supported_straight_postures(point, normal, tangent,
                                                                       source_start_normal, constrained)
                            self.audit.emit('supported_stroke_candidates',
                                            'Searched for whole-stroke contact before additional endpoint solves',
                                            level='DEBUG', data={'candidates':len(options), 'depth':depth})
                            for option in reversed(options):
                                attempts.appendleft((option, False, 'quality_fallback', False))
                    if 0 < depth <= 2 and not split_expired():
                        # Keep the rest of the nominal candidate generator.
                        # A child with no material contact gets its finite
                        # local options before another broad pose search.
                        reserve = split_remaining()
                        proposals = []
                        if reserve > .02:
                            with self.audit.optional_search_deadline(reserve):
                                proposals = spatial_options()
                        for proposal in reversed(proposals):
                            attempts.appendleft((proposal, False, 'quality_fallback', False))
                    # A contact failure at an endpoint cannot be repaired
                    # just by halving this edge. At an interior sample a
                    # different piecewise joint path might help, but only at
                    # a resolvable scale and with independently supported ends.
                    if (deferred_split is None and self._can_refine_source_edge(expected_length,depth)
                            and self.deposition_support.contacts(actual_points[[0,-1]],actual_normals[[0,-1]],bead_height).all()):
                        note_split(selected_mode)
                    continue
                sweep = self.world.sweep(self.q, q, contact)
                if not sweep.clear:
                    reasons.add('DEPOSITION_SWEEP_COLLISION', pair=sweep.pair, reason=sweep.reason)
                    # A clear endpoint can still collide during joint-linear
                    # interpolation. Try a separately verified non-extruding
                    # reorientation followed by the same supported source edge.
                    if candidate.clearance and try_aligned(candidate,selected_mode):
                        return self._print_segment(point,normal,tangent,rotary,extrusion,depth,budget)
                    continue
                affine=self._affine_deposition(q)
                volume = corrected_extrusion*np.pi*(self.machine.filament_diameter/2)**2
                width = volume/(motion_length*bead_height)
                trace_edges = np.diff(actual_points, axis=0)
                trace_lengths = np.linalg.norm(trace_edges, axis=1)
                trace_valid = trace_lengths > PATH_POSITION_EPSILON
                if np.any(trace_valid):
                    trace_ups = actual_normals[1:] if trace_valid.all() else actual_normals[1:][trace_valid]
                    trace_tangents = ((actual_points[1:][trace_valid] - actual_points[:-1][trace_valid])
                                      / trace_lengths[trace_valid][:, None])
                    trace_projected = trace_ups - trace_tangents * np.einsum(
                        'ij,ij->i', trace_ups, trace_tangents)[:, None]
                    if (not np.isfinite(trace_projected).all()
                            or np.any(np.linalg.norm(trace_projected, axis=1) < 1e-8)):
                        reasons.add('SUPPORT_BUILD_NORMAL', point=point)
                        continue
                # The sweep checks the *prior* occupancy, not the bead the
                # command is about to create. Reject trapping postures before
                # publishing any material, including on recursive children.
                profiled_future = ((self._field_active or getattr(self,'_local_future_access_targets',()))
                                   and getattr(self,'_height_profile',None) is not None
                                   and getattr(self,'_verify_prefix',None) is None
                                   and self.world.has_material_geometry()
                                   and self.world.material_geometry is self.support)
                if profiled_future:
                    from .deposition_recovery import prospective_bead_rejection
                    rejection=prospective_bead_rejection(self,q,point,actual_points,actual_normals,bead_height,width,affine)
                    if rejection is not None:
                        reasons.add(rejection,point=point)
                        if rejection=='POST_DEPOSITION_COLLISION':
                            self.audit.emit('post_deposition_collision','Rejected a candidate which would obstruct its own exit',level='DEBUG',data={'point':point,'depth':depth})
                        continue
                elif (getattr(self,'_verify_prefix',None) is None
                        and self.world.has_material_geometry()
                        and self.world.material_geometry is self.support):
                    # A fresh bead can intersect the tool even though the
                    # incoming sweep certified the empty-of-this-bead pose.
                    # Every ordinary and fallback candidate gets this check;
                    # profiled paths already ran the complete prospective gate.
                    from .deposition_recovery import post_deposition_pose_collision
                    collision = post_deposition_pose_collision(
                        self, q, point, actual_points, actual_normals, bead_height, width, affine)
                    if not collision.clear:
                        reasons.add('POST_DEPOSITION_COLLISION', pair=collision.pair,
                                    reason=collision.reason, point=point)
                        self.audit.emit('post_deposition_collision',
                                        'Rejected a candidate whose fresh bead intersects the tool',
                                        level='DEBUG', data={'point':point, 'depth':depth,
                                                             'pair':collision.pair,
                                                             'reason':collision.reason})
                        continue
                if selected_mode == "planar_fallback" and not self._contour_fallback:
                    self._fallback("Selected a checked free-heading motion by geometric, time and transformation costs")
                with self.audit.transaction():
                    decision = None
                    if self.settings.instruction_math:
                        decision = self._selection_math(candidate)
                        decision.update(interpolation_equation="max(norm(TCP_part(q(u)) - circle(u))) over motion trace" if self._curve is not None else "max(norm(TCP_part(q(u)) - lerp(start, end, u))) for u = 0.25, 0.5, 0.75",
                                        interpolation_error_mm=error, interpolation_limit_mm=geometric_limit,
                                        interpolation_samples=samples, collision_sweep_passed=True,
                                        collision_samples=sweep.samples, subdivision_depth=depth)
                        decision.update(deposition_support_passed=True, support_samples=count,
                                        layer_thickness_mm=bead_height,maximum_normal_error_degrees=maximum_normal_error,
                                        extrusion_equation='E_command = E_source * executed_arc_length / source_arc_length' if self._curve is not None else 'E_command = E_source * executed_arc_length / endpoint_chord_length',
                                        source_arc_length_mm=expected_length if self._curve is not None else None,
                                        executed_arc_length_mm=motion_length, endpoint_chord_length_mm=length,
                                        source_filament_mm=extrusion, commanded_filament_mm=corrected_extrusion)
                    # Deposition annotations must describe actual commanded
                    # joint movement, not the presence of a field mapping.
                    # Genuine fallback/quality decisions keep their own labels.
                    executed_mode = executed_extrusion_mode(
                        selected_mode,self.kinematics.rotary,self.q,q)
                    if executed_mode == 'rotary' and (getattr(self,'_prefer_bed_yaw',False)
                            or requested_rotary):
                        self._contour_fallback = False
                    self._append(q, point, normal, "extrude", executed_mode, corrected_extrusion, motion_length/self.settings.print_speed, decision=decision,bead_height=float(bead_height))
                    self._deposit_trace(actual_points, actual_normals, bead_height, width,affine)
                    if budget.get('arc_proof') and not self.world.check_pose(
                            self.kinematics.forward(self.q), point).clear:
                        raise PlanningError('NO_DEPOSITION_ROUTE', 'Private arc exit obstructed')
                    self._path_beads.append([len(self.plan.instructions)-1, bead_height, width])
                    if hasattr(self, '_parallel_bead_records'):
                        self._parallel_bead_records.append(self._path_beads[-1].copy())
                    self._target_start_normal=np.asarray(normal).copy()
                    if self._field_active and self._curve is None and degraded:
                        anchor = self._field_adjustment
                        if (anchor is None or not affine or not self._affine_deposition(anchor[0])
                                or angle(anchor[1], normal)>self.settings.orientation_tolerance+1e-6):
                            self._field_adjustment = (q.copy(), np.asarray(normal).copy(), maximum_normal_error)
                    else:
                        self._field_adjustment = None
                    if degraded:
                        quality=self.plan.stats.setdefault('quality_degradation',{'segments':0,'maximum_degrees':0.,
                                      'limit_degrees':None,'posture_policy':'unrestricted'})
                        quality['segments']+=1;quality['maximum_degrees']=max(quality['maximum_degrees'],maximum_normal_error)
                        key=(self._context['chunk'],self._context['layer'])
                        if key not in self._quality_reported:
                            self._quality_reported.add(key)
                            self.audit.emit('quality_degradation','Accepted checked print-normal adjustment; posture quantities remain soft objectives',
                                        level='WARNING',data={'maximum_degrees':maximum_normal_error,'limit_degrees':None,
                                              'posture_policy':'unrestricted','bead_height_mm':bead_height})
                return
            # Reserve time for the actual subdivision proposal. Previously
            # generating further pose families could consume the entire parent
            # deadline before an already recorded split was ever attempted.
            if split_expired():
                break
        if deferred_split is None:
            deferred_split = inherited_split
            if deferred_split is not None and split_search_started is None:
                split_search_started = time.monotonic()
        if rejected_support is None:
            rejected_support = inherited_support_error
        if budget.get('fixed_contour_only'):
            raise PlanningError('NO_DEPOSITION_ROUTE','Fixed-frame proposal failed a deposition check',
                                point=point, causes=reasons.records())
        if (depth == 0 and self._curve is None
                and getattr(self, '_height_profile', None) is not None
                and getattr(self, '_future_access_targets', ())
                and not budget.get('access_reframe')
                and any(row.get('code') == 'FUTURE_ACCESS_BLOCKED' for row in reasons.records())):
            from .deposition_recovery import try_access_reframe
            budget['access_reframe'] = True
            if try_access_reframe(self, point, normal, tangent, rotary, extrusion,
                                  source_start_normal, quality_limit, budget):
                return
        if depth==0 and not budget.get('preferred_tried') and not split_expired():
            # A provisional split must not starve the independent contact-pose
            # family, but it also must not consume the subdivision reserve.
            # Try that family once at the original edge within the remaining
            # reserve before any material is committed to recursive children.
            budget['preferred_tried']=True
            reserve=split_remaining()
            pairs=[]
            if reserve>.02:
                with self.audit.optional_search_deadline(reserve):
                    pairs=self._preferred_clearance_candidates(point,normal,tangent,rotary,'quality_fallback',deposition=True)
            if pairs:
                budget['forced_options']=[candidate for candidate,_ in pairs]
                budget['edge_fallback']=(deferred_split, rejected_support,
                                         rejected_contact_keys, colliding_endpoints)
                self.audit.emit('contact_clearance','Trying supported contact poses before source subdivision',
                                data={'candidates':len(pairs),'source_target_unchanged':True})
                return self._print_segment(point,normal,tangent,rotary,extrusion,depth,budget)
        edge_key=(start_point.tobytes(),np.asarray(point).tobytes())
        local_tried=budget.setdefault('collision_posture_trials',set())
        # Discrete normal-clearance rings can miss a narrow collision-free
        # tilt azimuth even on a wrist-sequenced machine. The bounded local
        # joint/TCP proposals below are generic, endpoint-checked, and still
        # require every normal sweep, support and volume gate in the main loop.
        if (depth<=2 and self._curve is None
                and edge_key in budget.get('collision_edges',()) and edge_key not in local_tried
                and len(local_tried)<4):
            local_tried.add(edge_key)
            from .clearance_recovery import local_clearance_candidates
            options=[]
            # Keep a small slice of the enclosing segment allowance for an
            # already recorded subdivision even when its optional-search
            # reserve has expired. Never extend the enclosing deadline.
            remaining=self.audit.remaining_deadline() if hasattr(self.audit,'remaining_deadline') else None
            if remaining is None:
                budget_seconds = split_remaining()
            else:
                keep=max(0., remaining-max(.25,self.settings.segment_time_limit*.02))
                budget_seconds=keep if split_expired() else min(keep, max(split_remaining(), 0.))
                budget_seconds=min(budget_seconds, 3., self.settings.segment_time_limit*.2)
            if budget_seconds>.02:
                with self.audit.deadline(budget_seconds, point=point,
                                         chunk=self._context.get('chunk'),layer=self._context.get('layer')):
                    options=local_clearance_candidates(self.kinematics,self.world,self.settings,self.audit,
                        self.q,point,normal,tangent,strict_heading=rotary and not self.settings.allow_planar_fallback,
                        start=start_point)
            self.audit.checkpoint()
            if options:
                budget['forced_options']=options
                budget['forced_mode']='quality_fallback'
                budget['edge_fallback']=(deferred_split,rejected_support,rejected_contact_keys,colliding_endpoints)
                self.audit.emit('local_collision_recovery','Trying TCP-projected nearby joint postures',data={'candidates':len(options),'point':point})
                return self._print_segment(point,normal,tangent,rotary,extrusion,depth,budget)
        if (depth==0 or (depth<=2 and rejected_support is not None)) and not split_expired():
            reserve=split_remaining()
            options=[]
            if reserve>.02:
                with self.audit.optional_search_deadline(reserve):
                    options=spatial_options()
            if options:
                budget['forced_options']=options
                budget['edge_fallback']=(deferred_split, rejected_support,
                                         rejected_contact_keys, colliding_endpoints)
                budget['alignment_trials']=set()
                return self._print_segment(point,normal,tangent,rotary,extrusion,depth,budget)
        if deferred_split is not None and self._can_refine_source_edge(length,depth):
            midpoint, middle_normal, middle_tangent, selected_mode = deferred_split
            if hasattr(self.audit,'record_segment_geometry'):
                self.audit.record_segment_geometry(start_point, point, normal, tangent,
                                                   depth, budget['remaining'], midpoint=midpoint)
            self.audit.emit('deferred_subdivision', 'Direct pose alternatives exhausted; subdividing the source segment',
                            level='DEBUG', data={'depth':depth,'point':point})
            if selected_mode == 'planar_fallback' and not self._contour_fallback:
                self._fallback('Subdividing the segment with conventional motion after rotary search')
            # Reserve a bounded slice of the enclosing deadline for the
            # sibling half instead of letting a recursive first child consume
            # all of it. Unused time returns to the parent deadline; no child
            # can extend the top-level segment allowance.
            with self.audit.split_deadline(reserve=max(.25, self.settings.segment_time_limit*.02)):
                self._print_segment(midpoint, middle_normal, middle_tangent, rotary, extrusion/2, depth+1, budget)
            self._print_segment(point, normal, tangent, rotary, extrusion/2, depth+1, budget)
            return
        if rejected_support is not None:
            if reasons.records():
                original = rejected_support.as_reason()
                rejected_support.details['causes'] = [original, *reasons.records()]
            raise rejected_support
        raise PlanningError("NO_DEPOSITION_ROUTE", "No feasible deposition route found in the bounded search; export is blocked", point=point, normal=normal, chunk=self._context["chunk"], layer=self._context["layer"], depth=depth, causes=reasons.records())

    @property
    def deposition_support(self):
        return self.support if self._path_support is None else self._path_support

    def _plan_path(self, chunk, path, mapped, material_area, path_index):
        previous=self._path_support
        if previous is None:self._path_support=self.support.frozen()
        try:
            from .facet_smoothing import try_wall
            if try_wall(self, chunk, path, mapped, material_area, path_index):
                return True
            from .inplane_shortcut import try_row
            if try_row(self, chunk, path, mapped, material_area, path_index):
                return True
            if path.front is not None:
                from .deposition_routes import find_raster_route
                route = find_raster_route(self, chunk, path, mapped)
                if route is not None:
                    return self._plan_path_impl(chunk, route.path, route.mapped, material_area, path_index, route)
                path = replace(path, front=None)
            from .sharp_return_wall import try_sharp_return_seams
            if try_sharp_return_seams(self, chunk, path, mapped, material_area, path_index):
                return True
            from .path_arrival import plan_with_arrival_recovery
            return plan_with_arrival_recovery(self, chunk, path, mapped, material_area, path_index)
        finally:self._path_support=previous

    @timed('deposition.path')
    def _plan_path_impl(self, chunk, path, mapped, material_area, path_index, raster_route=None, orbit=None, *, arrival_limit=None):
        self._active_chunk=chunk
        self._field_adjustment = None
        self._fallback_anchor = None
        self._fallback_tangent = None
        self._last_source_tangent = None
        self._path_beads = []
        self._context.update(layer=path.layer, role=path.role)
        self._path_index = path_index
        self._curve=None
        if path.arc is not None:
            self._curve={**path.arc,'center':transform_points(chunk.to_part,path.arc['center']),
                         'normal':chunk.to_part[:3,2].copy()}
        scales = mapped.volume_scales
        arrays = (mapped.points, mapped.normals, mapped.source_points, path.points)
        if (any(a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() for a in arrays)
                or mapped.normals.shape != mapped.points.shape or mapped.source_points.shape != mapped.points.shape
                or scales.shape != (len(mapped.points),) or not np.isfinite(scales).all() or np.any(scales <= 0)):
            raise PlanningError("INVALID_MAPPED_PATH", "Path positions, normals or volume scales are invalid", role=path.role)
        thickness = self.settings.layer_height if path.thickness is None else path.thickness
        if not np.isfinite(thickness) or thickness <= 0:
            raise PlanningError("INVALID_PATH_THICKNESS", "A deposition path has invalid layer thickness", thickness=thickness)
        if path.arc is None and mapped.thickness_scales is not None:
            if (mapped.thickness_scales.shape != (len(mapped.points),)
                    or not np.isfinite(mapped.thickness_scales).all() or np.any(mapped.thickness_scales<=0)):
                raise PlanningError('INVALID_PATH_THICKNESS','Mapped physical layer heights are invalid')
            from .field import compact_mapped_roundoff
            mapped=compact_mapped_roundoff(mapped,thickness,self.audit)
            scales=mapped.volume_scales
        points = transform_points(chunk.to_part, mapped.points)
        normals = mapped.normals @ chunk.to_part[:3, :3].T

        original_lengths = np.linalg.norm(np.diff(path.points, axis=0), axis=1)
        source_lengths = (np.asarray([circle_length(a,b,self._curve) for a,b in zip(points[:-1],points[1:])])
                          if self._curve is not None else np.linalg.norm(np.diff(mapped.source_points, axis=0), axis=1))
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        cumulative = np.r_[0, np.cumsum(original_lengths)]
        source_distance = np.r_[0, np.cumsum(source_lengths)]
        filament_per_mm = thickness*self.settings.line_width/material_area
        if path.widths is not None:
            if (path.extrusion is not None or path.arc is not None or path.widths.shape!=(len(path.points)-1,)
                    or not np.isfinite(path.widths).all() or np.any(path.widths<=0) or np.any(path.widths>self.settings.line_width+1e-10)):
                raise PlanningError('INVALID_PATH_WIDTHS','Variable bead widths are invalid or conflict with explicit extrusion')
            cumulative_area=np.r_[0.,np.cumsum(original_lengths*path.widths)]
            amounts=np.diff(np.interp(source_distance,cumulative,cumulative_area))*thickness/material_area
        elif path.extrusion is not None:
            if (path.extrusion.shape != (len(path.points),) or not len(path.extrusion)
                    or not np.isfinite(path.extrusion).all() or np.any(path.extrusion < 0) or path.extrusion[0] != 0
                    or np.any((original_lengths == 0) & (path.extrusion[1:] > 0))):
                raise PlanningError("INVALID_PATH_EXTRUSION", "External extrusion does not correspond to the source path")
            external_e = np.interp(source_distance, cumulative, np.cumsum(path.extrusion))
            amounts = np.diff(external_e)
        else:
            amounts = source_lengths*filament_per_mm
        # ADAPTED from main.ipynb cell 17, lines 60-72 and 246-251:
        # volume-ratio extrusion correction.
        base_amounts = amounts
        from .path_roundoff import integrate_volume_amounts
        amounts, volume_integration = integrate_volume_amounts(base_amounts, scales, self.audit)
        volume_jump = volume_integration['jump_mask'] if volume_integration['adjusted'] else None
        volume_reallocation = volume_integration['reallocation'] if volume_integration['adjusted'] else None
        if (not np.isfinite(lengths).all() or not np.isfinite(normals).all() or not np.isfinite(source_distance).all()
                or not np.isfinite(cumulative).all() or not np.isfinite(amounts).all()):
            raise PlanningError("INVALID_MAPPED_PATH", "Path lengths or extrusion exceed the numerical range", role=path.role)

        physical_heights = thickness
        field_profile = None
        if mapped.thickness_scales is not None:
            physical_heights = thickness*mapped.thickness_scales
            if (physical_heights.shape != (len(points),) or not np.isfinite(physical_heights).all()
                    or np.any(physical_heights<=0)):
                raise PlanningError('INVALID_PATH_THICKNESS','Mapped physical layer heights are invalid')
            field_profile = (points, mapped.source_points, physical_heights)

        # Preserve the validated original mapping for exact straight-wall retry.
        # Earlier micro-interval compaction may change its vertex count.
        original_mapped = mapped
        resolution_changed = False
        # Keep the original integrals, then remove only geometry-certified
        # redundant vertices before any motion/arrival search. Field markers
        # remain intact; no microscopic edge is introduced by this operation.
        if self._curve is None and raster_route is None and orbit is None and not self.settings.intent_regions:
            from .deposition_resolution import compact_indices
            keep = compact_indices(points, mapped.source_points, normals,
                                   physical_heights if field_profile is not None else None,
                                   amounts, self.settings, thickness, lengths=lengths, scales=scales)
            if len(keep) < len(points):
                resolution_changed = True
                old_count = len(points)
                ids = keep[:-1]
                amounts = np.add.reduceat(amounts, ids)
                base_amounts = np.add.reduceat(base_amounts, ids)
                if volume_jump is not None:
                    volume_jump = np.logical_or.reduceat(volume_jump, ids)
                    volume_reallocation = np.add.reduceat(volume_reallocation, ids)
                source_lengths = np.add.reduceat(source_lengths, ids)
                source_distance = source_distance[keep]
                mapped = replace(mapped, points=mapped.points[keep], normals=mapped.normals[keep],
                                 volume_scales=scales[keep], source_points=mapped.source_points[keep],
                                 thickness_scales=None if field_profile is None else mapped.thickness_scales[keep])
                points, normals, scales = points[keep], normals[keep], scales[keep]
                edges = np.diff(points, axis=0); lengths = np.linalg.norm(edges, axis=1)
                if field_profile is not None:
                    physical_heights = physical_heights[keep]
                    field_profile = (points, mapped.source_points, physical_heights)
                self.audit.emit('deposition_resolution', 'Coalesced certified sub-resolution deposition geometry',
                                level='DEBUG', data={'removed_vertices':old_count-len(keep),
                                'minimum_segment_mm':self.settings.minimum_deposition_segment_mm,
                                'filament_mm':float(amounts.sum()), 'filament_dropped':0.})
        if (field_profile is not None and self._curve is None and raster_route is None
                and orbit is None and not self.settings.intent_regions):
            from .deposition_resolution import localize_micro_intervals
            localized=localize_micro_intervals(points,mapped.source_points,normals,physical_heights,
                amounts,base_amounts,source_lengths,self.settings,thickness)
            if localized is not None:
                resolution_changed = True
                keep,anchors,amounts,base_amounts,source_lengths,certificates=localized
                volume_jump = None; volume_reallocation = None
                local=mapped.points.copy();source=mapped.source_points.copy();points=points.copy()
                for a,b,c in anchors:
                    local[a]=local[b]=local[c];source[a]=source[b]=source[c];points[a]=points[b]=points[c]
                mapped=replace(mapped,points=local[keep],source_points=source[keep],normals=mapped.normals[keep],
                    volume_scales=scales[keep],thickness_scales=mapped.thickness_scales[keep])
                points,normals,scales,physical_heights=points[keep],normals[keep],scales[keep],physical_heights[keep]
                edges=np.diff(points,axis=0);lengths=np.linalg.norm(edges,axis=1)
                source_distance=np.r_[0.,np.cumsum(source_lengths)]
                field_profile=(points,mapped.source_points,physical_heights)
                self.audit.emit('deposition_height_resolution','Localized spatially sub-resolution height transitions',
                    level='DEBUG',data={'certificates':certificates,'filament_dropped':0.})
        from .path_roundoff import conserve_roundoff, resolvable_height_sides
        try:
            usable,amounts,roundoff_transfers=conserve_roundoff(lengths,source_lengths,amounts,filament_per_mm,
                                                               self.settings,path.role,self.audit,
                                                               mapped_field=field_profile is not None,
                                                               field_profile=field_profile, field_normals=normals)
        except PlanningError as error:
            if error.code != 'MAPPED_PATH_COLLAPSE' or field_profile is None or self._curve is not None:
                raise
            keep, replacements = resolvable_height_sides(lengths, source_lengths, points, mapped.source_points,
                                                         physical_heights, normals, self.settings)
            if not replacements:
                raise
            original_amounts = amounts
            volume_jump = None; volume_reallocation = None
            indices = keep[:-1]
            amounts = np.add.reduceat(amounts, indices)
            base_amounts = np.add.reduceat(base_amounts, indices)
            source_lengths = np.add.reduceat(source_lengths, indices)
            source_distance = source_distance[keep]
            mapped = replace(mapped, points=mapped.points[keep], normals=mapped.normals[keep],
                             volume_scales=scales[keep], source_points=mapped.source_points[keep],
                             thickness_scales=mapped.thickness_scales[keep])
            points, normals, scales, physical_heights = points[keep], normals[keep], scales[keep], physical_heights[keep]
            edges = np.diff(points, axis=0)
            lengths = np.linalg.norm(edges, axis=1)
            recovered = {int(np.searchsorted(keep,row['source_start'])):
                         {**row, 'filament_mm':float(original_amounts[row['source_start']:row['source_end']].sum())}
                         for row in replacements}
            usable,amounts,roundoff_transfers=conserve_roundoff(lengths,source_lengths,amounts,filament_per_mm,
                                                               self.settings,path.role,self.audit,mapped_field=True,
                                                               field_profile=(points,mapped.source_points,physical_heights),
                                                               field_normals=normals)
            self.audit.emit('path_height_side_compaction', 'Retained checked motion for a short one-sided field interval',
                            level='DEBUG',data={'replacements':list(recovered.values()), 'filament_dropped':0.})
        else:
            recovered = {}
        if resolution_changed and self.settings.instruction_math:
            for j in np.flatnonzero(usable):
                recovered.setdefault(int(j), {"resolution_compaction": True, "filament_mm":float(amounts[j])})
        ends = np.flatnonzero(usable)+1
        if not len(ends):
            if cumulative[-1]>PATH_POSITION_EPSILON:
                raise PlanningError('MAPPED_PATH_COLLAPSE','Mapping collapsed a meaningful original source path',
                                    source_length_mm=float(cumulative[-1]),role=path.role)
            return False
        invalid_extrusion = usable & (amounts <= 0)
        if np.any(invalid_extrusion):
            raise PlanningError("INVALID_PATH_EXTRUSION", "A deposition move has no positive extrusion", role=path.role,
                                segments=np.flatnonzero(invalid_extrusion))
        if np.any(np.max(np.abs(normals), axis=1) < 1e-12):
            raise PlanningError("INVALID_PATH_NORMAL", "A mapped deposition path has an undefined build normal", role=path.role)

        self._layer_thickness = thickness

        intent = local_intent(points.mean(axis=0), self.settings)
        classification = classify_contour(path.points, intent, self.settings.chord_tolerance, self.settings.smoothing, self.settings.smoothing_length)
        # A nonplanar build normal is also curvature evidence
        # when the top-view boundary happens to be rectangular.
        # Even a gentle field can command real rotary axes.
        # A three-degree variation threshold hid those
        # motions as conventional in the previous preview.
        varying_field = float(np.linalg.norm(mapped.normals-[0., 0., 1.], axis=1).max()) > 1e-5
        # XY curvature uses tangent-following rotary motion.
        # XZ/YZ curvature is already expressed by the field
        # normals: forcing tangent following on its square
        # cross-section would introduce artificial yaw flips.
        rotary = (classification.curved or path.arc is not None) and path.role in ("wall", "external")
        # A periodic radial chart defines the build normal directly. Its
        # unwrapped tooth-wall corners do not demand a tool-heading rotation.
        # The bed must follow the physical radial normal instead.
        annular_axis = None
        if path.annular_axis is not None and self.settings.intent=='auto' and not self.settings.intent_regions:
            from .annular_motion import normal_orbit
            proposed_axis=chunk.to_part[:3,:3]@np.asarray(path.annular_axis,float)
            if normal_orbit(normals,self.settings.orientation_tolerance,axis_hint=proposed_axis) is not None:
                annular_axis=proposed_axis
                rotary=False
        # A constant tilted field normal needs one arrival orientation, not
        # a succession of new rotary poses along an otherwise straight stroke.
        # The normal itself remains mandatory at every endpoint. A local field
        # may be treated as posture-stationary only when one actual normal
        # covers the complete stroke within the configured angle tolerance.
        self._field_active = bool(annular_axis is not None or (varying_field and
                                  (rotary or field_requires_turn(
                                      normals,self.settings.orientation_tolerance))))
        if intent == "faceted":
            rotary = False
        # A curved wall with a constant build normal has a topology-derived
        # bed-driven yaw family even when it is not a circle. A checked held
        # posture is still recovery, not the primary contour strategy.
        from .rotary_heading import bed_turn_axes
        self._prefer_bed_yaw = bool(rotary and self._curve is None
            and np.max(np.linalg.norm(normals-normals[0],axis=1))<=1e-8
            and bed_turn_axes(self.kinematics))
        if (rotary and path.arc is None and self.settings.smoothing and self.settings.intent!='faceted'
                and mapped.thickness_scales is None
                and not self.settings.intent_regions and path.extrusion is None and path.widths is None
                and (self.kinematics.analytic_cartesian or self.kinematics.wrist_sequence
                     or self.kinematics.generic_ik.single_turn_periods)
                and np.array_equal(path.points,mapped.points) and np.array_equal(mapped.source_points,path.points)
                and np.array_equal(scales,np.ones(len(scales)))
                and np.array_equal(mapped.normals,np.tile([0.,0.,1.],(len(scales),1)))
                and len(classification.segment_rotary) and classification.segment_rotary.all()):
            fitted=fit_circle(path.points,min(self.settings.chord_tolerance*.6,self.settings.line_width*.1),
                              max_chord_error=self.settings.chord_tolerance*.2)
            if fitted is not None:
                anchors,arc=fitted
                if not (self.kinematics.analytic_cartesian or self.kinematics.wrist_sequence):
                    from .circle_path import best_joint_circle
                    try:
                        # This is a *speculative optimisation*, not a new
                        # fallback prohibition.  A short shared budget keeps
                        # failed winding search from dominating the next layer.
                        with self.audit.deadline(min(self.settings.arrival_time_limit, 8.),
                                                 operation='circle_winding'):
                            anchors, arc, orbit = best_joint_circle(
                                self, anchors, arc, chunk.to_part)
                    except PlanningError as exc:
                        if exc.code != 'SEGMENT_TIME_LIMIT':
                            raise
                        self.audit.checkpoint()
                    # No safe single-axis entry? Retain the certified 60-span
                    # circle for regular rotary IK.  The ordinary candidate
                    # groups and allow_planar_fallback option remain intact:
                    # no special rotary-only flag or new terminal error.
            if fitted is not None:
                self.audit.emit('circle_path','Fitted a smooth circular contour within the geometry tolerance',
                                data={**arc, 'orbit_axis':self.machine.axes[orbit.axis].name if orbit else None,
                                      'rotary_optimisation': 'checked full winding' if orbit else 'compact circle, ordinary rotary and fallback search',
                                      'planar_fallback_still_permitted':bool(self.settings.allow_planar_fallback)},
                                math={'command_fidelity':'fit error + executed arc error <= chord tolerance',
                                'normal':'constant local Z; identity inverse map and unit volume scale'})
                compact_path=replace(path,points=anchors,arc=arc)
                compact_map=replace(mapped,points=anchors,normals=np.tile([0.,0.,1.],(len(anchors),1)),
                                    source_points=anchors,volume_scales=np.ones(len(anchors)))
                return self._plan_path_impl(chunk,compact_path,compact_map,material_area,path_index,orbit=orbit,arrival_limit=arrival_limit)
        # Resampling a straight affine path does not add fidelity. Retain every
        # actual corner and limit this proof to stock rigid kinematics, identity
        # geometry/volume, constant local normals and conventional strategy.
        # Fields, external variable flow, explicit intent regions and rotary
        # contours keep their original samples.
        extended_affine = False
        if (self.settings.instruction_shortcut_version >= 8 and self.settings.fast_slicing
                and not rotary and not varying_field and path.role in ('solid','infill','wall')):
            from .translation_symmetry import certified_xyz_carriage_equivariance
            # This certificate concerns the immutable configured joint chain.
            # All actual motions still go through the ordinary support, FK,
            # joint-limit, scaled-tolerance and swept-collision gates.
            extended_affine = getattr(self.kinematics, '_shortcut_xyz_equivariant', None)
            if extended_affine is None:
                extended_affine = self.kinematics._shortcut_xyz_equivariant = certified_xyz_carriage_equivariance(self.kinematics)
        if ((self.kinematics.analytic_cartesian or extended_affine or
             (self.settings.instruction_shortcut_version >= 4 and self.kinematics.wrist_sequence))
                and not rotary and not varying_field and mapped.thickness_scales is None
                and self.settings.intent!='curved' and not self.settings.intent_regions
                and path.role in ('solid','infill','wall') and path.extrusion is None and path.widths is None
                and len(path.points)==len(mapped.points) and len(path.points)>2
                and np.array_equal(path.points,mapped.points)
                and np.array_equal(mapped.source_points,path.points)
                and np.array_equal(scales,np.ones(len(scales)))
                and np.array_equal(mapped.normals,np.tile([0.,0.,1.],(len(scales),1)))
                and np.all(original_lengths>PATH_POSITION_EPSILON)):
            keep=[0]
            for index in range(1,len(points)-1):
                before=path.points[index]-path.points[keep[-1]]
                after=path.points[index+1]-path.points[index]
                if (not extended_affine or np.linalg.norm(before+after)<=1024*self.support.spacing) and np.dot(before,after)>0 and np.linalg.norm(np.cross(before,after))<=1e-10*min(np.linalg.norm(before),np.linalg.norm(after)):
                    continue
                keep.append(index)
            keep.append(len(points)-1)
            if len(keep)<len(points):
                valid=True
                for left,right in zip(keep[:-1],keep[1:]):
                    direction=path.points[right]-path.points[left]
                    delta=path.points[left:right+1]-path.points[left]
                    u=delta@direction/np.dot(direction,direction)
                    error=np.linalg.norm(delta-u[:,None]*direction,axis=1)
                    valid &= bool(np.max(error)<=1e-9 and np.all(np.diff(u)>=0))
                if valid:
                    indices=np.asarray(keep)
                    if path.role=='wall' and classify_contour(path.points[indices],intent,self.settings.chord_tolerance,
                            self.settings.smoothing,self.settings.smoothing_length).curved:
                        indices=np.arange(len(points))
                    if len(indices)==len(points):valid=False
                if valid:
                    self.audit.emit('affine_path','Coalesced redundant straight conventional samples',
                        data={'original_points':len(points),'retained_points':len(indices),'maximum_deviation_mm':1e-9},
                        math={'proof':'identity inverse map; unit volume scales; constant normal; no variable extrusion; collinear monotone subpaths; certified rigid/XYZ translation kinematics. Firmware sweep and support checks still run.'})
                    compact_path=replace(path,points=path.points[indices])
                    compact_map=replace(mapped,points=mapped.points[indices],normals=mapped.normals[indices],
                                        source_points=mapped.source_points[indices],volume_scales=scales[indices])
                    return self._plan_path_impl(chunk,compact_path,compact_map,material_area,path_index,arrival_limit=arrival_limit)
        # Validate the FINAL geometry once. Exact straight-path compaction and
        # tolerance-bounded circle proposals above recurse with their actual
        # paths; checking the discarded intermediate representation as well
        # doubled support work. Executed FK support remains checked below.
        support_points,support_normals=points,normals
        if self._curve is not None:
            support_points=[]
            for a,b in zip(points[:-1],points[1:]):
                count=max(2,int(np.ceil(circle_length(a,b,self._curve)/self.support.spacing)))
                support_points.extend(map(circle_interpolator(a, b, self._curve), np.linspace(0,1,count+1)))
            support_points=np.asarray(support_points);support_normals=np.tile(self._curve['normal'],(len(support_points),1))
        # Nominal field normals are a proposal, not an admissibility cap.
        # A nominal underside without contact must not veto every other tool
        # orientation before the actual-motion contact checks can evaluate it.
        # Each executed segment still calls check_path/check_motion below.
        from .instruction_shortcuts import ProofAudit
        try:
            self._supported_path = self.deposition_support.check_path(support_points, support_normals, physical_heights, path.role, ProofAudit(self.audit),
                                                           {"chunk": chunk.id, "layer": path.layer, "contour": path_index})
        except PlanningError as exc:
            if exc.code!='UNSUPPORTED_DEPOSITION':raise
            self._supported_path=None
            self.audit.emit('nominal_support_declined','Nominal layer normal lacks contact; actual posture candidates still require checked material support',
                            level='DEBUG',data={'code':exc.code,'unsupported_samples':exc.details.get('unsupported_samples')})
        self.audit.emit("classify", f"{path.role}: {'rotary' if rotary or self._field_active else 'conventional'} · {classification.reason}", data={"curved": rotary or self._field_active, "tangent_following": rotary, "confidence": classification.confidence, "intent": intent, "varying_field": varying_field, "field_requires_turn": self._field_active, "role": path.role, "evidence": classification.evidence}, math={"turn_angles_degrees": classification.turns, "segment_rotary": classification.segment_rotary, "points": points, "normals": normals}, visual={"contour": points, "mode": "rotary" if rotary or self._field_active else "conventional", "chunk": chunk.id, "layer": path.layer, "role": path.role})
        start = ends[0]-1
        tangent = (unit(np.cross(self._curve['normal'],points[start]-self._curve['center']))*self._curve['direction']
                   if self._curve is not None else edges[start]/lengths[start])
        if not self.settings.intent_regions:
            selected = rotary if self.settings.intent == 'auto' else self.settings.intent == 'curved'
            if selected and self.settings.intent == 'auto' and len(classification.segment_rotary) and path.arc is None:
                distances=(source_distance[ends-1]+source_distance[ends])*.5
                ids=np.minimum(len(classification.segment_rotary)-1,np.searchsorted(cumulative[1:],distances,side='right'))
                strategies=np.asarray(classification.segment_rotary[ids],dtype=bool)
            else:
                strategies=np.full(len(ends),selected,dtype=bool)
        else:
            strategies = []
            for index in ends:
                point_intent = local_intent(points[index], self.settings)
                selected = rotary if point_intent == "auto" else point_intent == "curved"
                if selected and point_intent == "auto" and len(classification.segment_rotary) and path.arc is None:
                    distance = (source_distance[index-1]+source_distance[index])*.5
                    source_index = min(len(classification.segment_rotary)-1, int(np.searchsorted(cumulative[1:], distance, side="right")))
                    selected = bool(classification.segment_rotary[source_index])
                strategies.append(selected)
            strategies = np.asarray(strategies, dtype=bool)

        # Precompute each contiguous rotary run end once, not a suffix scan per retry.
        run_ends = np.minimum.accumulate(np.where(strategies, len(ends), np.arange(len(ends)))[::-1])[::-1]
        def run_lookahead(position):
            if not strategies[position]:
                return None
            stop = int(run_ends[position])
            run = ends[position:stop]
            if len(run) <= 3:
                return None
            indices = run[np.linspace(0, len(run)-1, min(12, len(run))).astype(int)]
            return [(points[j], normals[j],unit(np.cross(self._curve['normal'],points[j]-self._curve['center']))*self._curve['direction']
                    if self._curve is not None else edges[j-1]/lengths[j-1]) for j in indices]

        self._last_source_tangent = np.asarray(tangent, dtype=float).copy()
        from .position_budget import position_budget, first_piece_length
        first_end=int(ends[0])
        first_length=(circle_length(points[start],points[first_end],self._curve) if self._curve is not None else float(lengths[first_end-1]))
        first_length=first_piece_length(first_length,physical_heights[first_end-1:first_end+1] if mapped.thickness_scales is not None and self._curve is None else None,thickness)
        # The complete path is available here, unlike the sparse generic
        # lookahead. Pass a transient winding proposal only to this arrival.
        self._annular_arrival_path=None
        self._annular_spindle_axis=None
        if self._field_active and self.settings.intent!='faceted' and not self.settings.intent_regions:
            from .annular_motion import normal_orbit
            if normal_orbit(normals[start:],self.settings.orientation_tolerance,axis_hint=annular_axis) is not None:
                self._annular_arrival_path=(points[start:],normals[start:],annular_axis)
        if orbit is None and raster_route is None:
            from .coherent_wall import try_coherent_wall
            if try_coherent_wall(self,path,mapped,points,normals,ends,strategies,amounts,thickness):
                self._annular_arrival_path=None
                return True
            from .coherent_wall import try_profiled_seams
            if (not np.any(strategies) and try_profiled_seams(self,chunk,path,mapped,points,normals,material_area,path_index)):
                self._annular_arrival_path=None
                return True
            from .independent_wall import try_independent_wall
            if try_independent_wall(self,path,mapped,points,normals,ends,strategies,amounts,thickness):
                self._annular_arrival_path=None
                return True
            from .sharp_return_wall import try_stationary_local_proof
            if try_stationary_local_proof(self,chunk,path,mapped,points,normals,ends,strategies,material_area,path_index):
                self._annular_arrival_path=None
                return True
            # A constant-normal mapped wall can have redundant source samples
            # even when the inverse chart is not identity. After the original
            # coherent proposal fails, avoid forcing a microscopic straight
            # sub-edge to invent a new posture and a separate TCP budget.
            # No explicit flow, height, intent or heading markers are erased.
            if (getattr(self,'_verify_prefix',None) is None
                    and not getattr(self,'_in_edge_recovery',False)
                    and path.role=='wall' and path.arc is None and path.front is None
                    and path.annular_axis is None and path.widths is None and path.extrusion is None
                    and mapped.thickness_scales is None and self.settings.intent=='auto'
                    and not self.settings.intent_regions and not rotary and not self._field_active
                    and not np.any(strategies) and normals[0,2]<-1e-8
                    and np.array_equal(path.points,original_mapped.source_points)
                    and len(path.points)==len(original_mapped.points)):
                from .deposition_resolution import exact_straight_wall_indices
                indices=exact_straight_wall_indices(path.points,
                    transform_points(chunk.to_part,original_mapped.points),
                    original_mapped.normals @ chunk.to_part[:3,:3].T,
                    original_mapped.volume_scales,self.settings.segment_length)
                if (len(indices)<len(points) and not classify_contour(path.points[indices],intent,
                        self.settings.chord_tolerance,self.settings.smoothing,self.settings.smoothing_length).curved):
                    self.audit.emit('mapped_straight_wall_retry','Coalesced exact straight constant-flow mapped wall samples',
                        data={'original_points':len(original_mapped.points),'resolution_points':len(points),
                              'retained_points':len(indices),'filament_dropped':0.})
                    compact_path=replace(path,points=path.points[indices])
                    compact_map=replace(original_mapped,points=original_mapped.points[indices],normals=original_mapped.normals[indices],
                                        source_points=original_mapped.source_points[indices],volume_scales=original_mapped.volume_scales[indices])
                    return self._plan_path_impl(chunk,compact_path,compact_map,material_area,path_index,arrival_limit=arrival_limit)
        arrival_seconds = self.settings.arrival_time_limit if arrival_limit is None else arrival_limit
        with self.audit.deadline(arrival_seconds, chunk=chunk.id, layer=path.layer, contour=path_index, operation="arrival"):
            if orbit is not None:
                first = orbit.candidate(self.kinematics, 0., points[start], normals[start], tangent, self.q)
                self._commit_arrival(first, orbit.arrival, normals[start])
            elif raster_route is not None:
                self._commit_arrival(raster_route.start, raster_route.arrival, normals[start])
            else:
                with position_budget(self,first_length):
                    self.travel_to(points[start], normals[start], tangent, bool(strategies[0]), run_lookahead(0))
        self._annular_arrival_path=None
        if getattr(self.settings,'segment_position_tolerance_factor',0.):
            # Arrival commands record physical coordinates; deposition length
            # must be measured from the intended source start, not that offset.
            self.current_point=np.asarray(points[start]).copy()
        boundary=getattr(self,'_resume_path_boundary',None)
        path_state_id=None
        if (boundary is not None and not self.plan.preview and orbit is None and raster_route is None and len(ends)>1
                and self.world.has_material_geometry() and not self.world.assumed_solids):
            from uuid import uuid4
            path_state_id=uuid4().hex
            state=dict(id=path_state_id, role=path.role, layer=path.layer, front=path.front,
                       widths=path.widths, extrusion=path.extrusion,
                       source_points=mapped.source_points, thickness_scales=mapped.thickness_scales,
                       points=points,normals=normals,edges=edges,lengths=lengths,ends=ends,
                       strategies=strategies,physical_heights=physical_heights,thickness=thickness,
                       amounts=amounts,base_amounts=base_amounts,source_lengths=source_lengths,
                       scales=scales,roundoff_transfers=roundoff_transfers,recovered=recovered,
                       curve=self._curve,field_active=self._field_active,
                       supported_path=None if self._supported_path is None else asdict(self._supported_path),
                       support_limit=self._path_support._bead_limit if self._path_support is not None else len(self.support.beads),
                       path_begin=len(self.plan.instructions))
            self.audit.emit('resume_path_state','Saved prepared source-edge continuation',level='DEBUG',data=state)
            self._edge_bead_cursor=0
            self._save_edge_boundary(path_state_id,0)
        return self._execute_path_edges(chunk,path,mapped,points,normals,edges,lengths,ends,strategies,
            physical_heights,thickness,amounts,base_amounts,source_lengths,scales,roundoff_transfers,recovered,
            path_index,raster_route,orbit,path_state_id=path_state_id)

    def _save_edge_boundary(self,state_id,position):
        if not self.world.has_material_geometry() or self.world.assumed_solids:
            return
        runtime={name:getattr(self,name,None) for name in ('_contour_fallback','_fallback_anchor',
            '_fallback_tangent','_field_adjustment','_last_source_tangent','_layer_thickness','_source_heading_required','_prefer_bed_yaw','_annular_spindle_axis')}
        self._emit_resume_checkpoint('resume_edge_checkpoint','Completed source-edge boundary',level='DEBUG',
            data={**self._resume_path_boundary,'instructions':len(self.plan.instructions),
                  'edge_position':position,'path_state_id':state_id,'path_runtime':runtime,
                  'beads':self._path_beads[self._edge_bead_cursor:], 'fallbacks':self.fallback_count,
                  'quality_degradation':self.plan.stats.get('quality_degradation')})
        self._edge_bead_cursor=len(self._path_beads)

    def _continue_saved_edges(self,chunk,resume,path_index, *, prepared=None):
        from types import SimpleNamespace
        from .support import SupportedPath
        state=resume.path_state; checkpoint=resume.checkpoint
        # The writer emits a partial boundary only while another edge remains.
        # Never let an empty range turn a damaged cursor into a finished path.
        from .resume_index import validate_edge_boundary
        position, limit = validate_edge_boundary(state, checkpoint, len(self.support.beads))
        self._active_chunk=chunk;self._path_index=path_index
        self._context.update(layer=state['layer'],role=state['role'])
        self._field_active=state['field_active']
        self._curve=state['curve']
        if self._curve is not None:
            self._curve={**self._curve,'center':np.asarray(self._curve['center']), 'normal':np.asarray(self._curve['normal'])}
        self._supported_path=None
        if state['supported_path'] is not None:
            sp=state['supported_path']
            self._supported_path=SupportedPath([(np.asarray(a),np.asarray(b)) for a,b in sp['bridges']],
                                               sp['samples'],[np.asarray(x) for x in sp['anchors']])
        self._prefer_bed_yaw=False
        for name,value in checkpoint['path_runtime'].items():
            if name in ('_fallback_anchor','_fallback_tangent','_last_source_tangent') and value is not None:
                value=np.asarray(value,dtype=float)
            elif name=='_field_adjustment' and value is not None:
                value=(np.asarray(value[0],dtype=float),np.asarray(value[1],dtype=float),value[2])
            setattr(self,name,value)
        self._path_beads=[[i,*v] for i,v in resume.beads.items() if i>=state['path_begin']]
        self._edge_bead_cursor=len(self._path_beads)
        # Older states omit front. Raster routes cannot publish partial edge
        # boundaries, so retain ordinary local wall screening for those states.
        path=SimpleNamespace(role=state['role'],layer=state['layer'],widths=state['widths'],
                             extrusion=state['extrusion'],front=state.get('front'))
        mapped=SimpleNamespace(source_points=np.asarray(state['source_points']),thickness_scales=state['thickness_scales'])
        arrays=[np.asarray(state[k]) for k in ('points','normals','edges','lengths','ends','strategies',
                                               'physical_heights','thickness','amounts','base_amounts','source_lengths','scales')]
        # Preserve scalars for ordinary non-variable-height paths.
        arrays[6]=state['physical_heights'] if np.ndim(state['physical_heights'])==0 else arrays[6]
        arrays[7]=float(state['thickness'])
        previous=self._path_support;self._path_support=self.support.frozen()
        self._path_support._bead_limit=limit
        if position==0 and not self._path_beads and len(arrays[8])>1:
            from .path_roundoff import integrate_volume_amounts
            recomputed, integration = integrate_volume_amounts(arrays[9], arrays[11], self.audit)
            if integration['adjusted']:
                arrays[8] = recomputed
        def continue_edges():
            return self._execute_path_edges(chunk,path,mapped,*arrays,
                {int(k):v for k,v in state['roundoff_transfers'].items()},
                {int(k):v for k,v in state['recovered'].items()},path_index,
                position_start=position,path_state_id=state['id'])

        try:
            # At the original arrival, no extrusion has yet fixed a seam.
            # Execute the saved state first. Use the verified prepared path
            # only for alternatives, since compaction can remove markers.
            if (prepared is not None and position == 0 and not self._path_beads
                    and state['path_begin'] == len(self.plan.instructions)
                    and path.role == 'wall' and path.front is None and self._curve is None):
                original, values, area = prepared
                if (original.role == path.role and original.front is None
                        and values.thickness_scales is not None
                        and np.array_equal(mapped.source_points[0], values.source_points[0])):
                    from .path_arrival import plan_with_arrival_recovery
                    return plan_with_arrival_recovery(self, chunk, original, values, area, path_index,
                                                      resume_first=continue_edges)
            return continue_edges()
        finally:self._path_support=previous

    def _execute_path_edges(self,chunk,path,mapped,points,normals,edges,lengths,ends,strategies,
                            physical_heights,thickness,amounts,base_amounts,source_lengths,scales,
                            roundoff_transfers,recovered,path_index,raster_route=None,orbit=None,*,
                            position_start=0,path_state_id=None):
        # Precompute each contiguous rotary run end once, not a suffix scan per retry.
        run_ends = np.minimum.accumulate(np.where(strategies, len(ends), np.arange(len(ends)))[::-1])[::-1]
        def run_lookahead(position):
            if not strategies[position]:
                return None
            stop = int(run_ends[position])
            run = ends[position:stop]
            if len(run) <= 3:
                return None
            indices = run[np.linspace(0, len(run)-1, min(12, len(run))).astype(int)]
            return [(points[j], normals[j],unit(np.cross(self._curve['normal'],points[j]-self._curve['center']))*self._curve['direction']
                    if self._curve is not None else edges[j-1]/lengths[j-1]) for j in indices]

        for position in range(position_start,len(ends)):
            index=ends[position]
            i = int(index)
            # This source edge belongs to this prepared contour. A previous
            # contour/chunk (or the other side of a zero-length field marker)
            # must never supply its intended start normal.
            self._target_start_normal=np.asarray(normals[i-1]).copy()
            if mapped.thickness_scales is not None:
                self._layer_thickness = float((physical_heights[i-1]+physical_heights[i])*.5)
            with self.audit.scope(instruction=len(self.plan.instructions), point=i, evaluation="pose_and_collision"):
                tangent = (unit(np.cross(self._curve['normal'],points[i]-self._curve['center']))*self._curve['direction']
                           if self._curve is not None else edges[i-1]/lengths[i-1])
                point_rotary = bool(strategies[position])
                from .position_budget import position_budget, first_piece_length
                edge_length=(circle_length(points[i-1],points[i],self._curve) if self._curve is not None else float(lengths[i-1]))
                entry_length=first_piece_length(edge_length,physical_heights[i-1:i+1] if mapped.thickness_scales is not None and self._curve is None else None,thickness)
                # Reconsider a previously rejected rotary orientation when
                # the *executed* tool heading no longer meets the same angular
                # fidelity cone used to accept machine poses. A fixed 30-degree
                # geometric delay is unrelated to the machine's configured
                # 3-degree (or other) deposition tolerance and can discard most
                # of a smoothly turning contour. Maintain a physical-distance
                # retry budget so tiny field subdivisions cannot trigger an
                # unlimited re-approach loop. The subsequent travel and
                # extrusion still undergo full physical certification.
                # A previously selected free-heading posture can already
                # attain all geometric lower bounds on this next automatic
                # edge. Test that proposal directly through the ordinary
                # deposition gates before any optional seam reacquisition.
                # If it fails, the same full rotary search is still present.
                coherent_endpoint = None
                if (point_rotary and self._contour_fallback and self.settings.allow_planar_fallback
                        and self._curve is None and mapped.thickness_scales is None
                        and orbit is None and raster_route is None
                        and local_intent(points[i], self.settings) == 'auto'
                        and local_intent(points[i-1], self.settings) == 'auto'
                        and np.linalg.norm(normals[i]-normals[i-1]) <= 1e-8):
                    from .quality import ideal_geometry, candidate_quality
                    held = self.kinematics.generic_ik.affine_continuation(
                        points[i], normals[i], tangent, self.q, self.settings, rotary=False)
                    if (held is not None and not held.degraded and ideal_geometry(held)
                            and candidate_quality(held)[3] == 0.
                            and self._candidate_direct_interpolation_ok(held, points[i])):
                        coherent_endpoint = held
                needs_rotary_reattempt = False
                if point_rotary and self._contour_fallback and coherent_endpoint is None:
                    from .local_motion import rotary_heading_reentry
                    current_pose = self.kinematics.forward(self.q)
                    current_bed_rotation = current_pose.frames[self.machine.bed][:3,:3]
                    current_tool_rotation = current_pose.frames[self.machine.tool][:3,:3]
                    actual_heading = (current_bed_rotation.T @ current_tool_rotation
                                      @ self.kinematics.tool_tangent)
                    needs_rotary_reattempt = rotary_heading_reentry(
                        actual_heading, tangent, points[i-1],
                        self._fallback_anchor, self.settings, normals[i-1])
                if needs_rotary_reattempt:
                    self._contour_fallback = False
                    self._fallback_tangent = tangent.copy()
                    self._fallback_anchor = points[i-1].copy()
                    try:
                        with self.audit.deadline(min(self.settings.arrival_time_limit, max(1., self.settings.segment_time_limit*.1)),
                                                 chunk=chunk.id, layer=path.layer,
                                                 contour=path_index, operation='rotary_retry'):
                            with position_budget(self,entry_length):
                                approach = self.travel_to(points[i-1], normals[i-1], tangent, True,
                                                          run_lookahead(position), local_retry=True)
                        self.audit.emit('rotary_retry', 'Checked the approach for a tangent-following retry',
                                        data={'chunk': chunk.id, 'layer': path.layer,
                                              'point': points[i-1], 'approach': approach})
                    except PlanningError as exc:
                        if exc.code not in ('NO_ARRIVAL_ROUTE', 'BUILD_DIRECTION_UNREACHABLE',
                                            'SEGMENT_TIME_LIMIT', 'NO_DEPOSITION_ROUTE'):
                            raise
                        # A failed non-extruding seam approach is not a failed
                        # rotary extrusion. Give the next edge its ordinary
                        # constrained search rather than restoring a sticky
                        # fallback based only on travel.
                        self._contour_fallback = False
                if position and point_rotary != strategies[position-1]:
                    # Straight sections release the tangent constraint. Their
                    # turns must not consume the next curved run's winding.
                    # Retain bounded fallback only within one coherent run.
                    self._contour_fallback = False
                    if point_rotary:
                        with self.audit.deadline(self.settings.arrival_time_limit, chunk=chunk.id, layer=path.layer, contour=path_index, operation="rotary_run_arrival"):
                            with position_budget(self,entry_length):
                                self.travel_to(points[i-1], normals[i-1], tangent, True, run_lookahead(position))
                if getattr(self.settings,'segment_position_tolerance_factor',0.):
                    # A transferred gap contributes its filament once. If
                    # still at the previous nominal endpoint, the checked
                    # chord also spans that gap. Resetting to the skipped
                    # vertex would count it again in the arc-length ratio.
                    transferred_gap = (
                        position > 0 and ends[position-1] < i-1
                        and self._curve is None and mapped.thickness_scales is None
                        and i-1 in roundoff_transfers
                        and np.array_equal(self.current_point, points[ends[position-1]])
                        and np.linalg.norm(self.current_point-points[i-1]) <= PATH_POSITION_EPSILON)
                    if not transferred_gap:
                        self.current_point=np.asarray(points[i-1]).copy()
                if self.settings.instruction_math:
                    self._source_calculation = {
                        "equations": ["E_base = integral(width ds)*layer_thickness/A_filament" if path.widths is not None else "E_base = source_length*layer_thickness*line_width/A_filament" if path.extrusion is None else "E_base = interpolated cumulative source E(end) - E(start)",
                                      "E_mapped = E_base*(J_volume_start + J_volume_end)/2",
                                      "E_subsegment = E_mapped/2^subdivision_depth; E_command = E_subsegment*executed_arc_length/source_arc_length" if self._curve is not None else "E_subsegment = E_mapped/2^subdivision_depth; E_command = E_subsegment*executed_arc_length/endpoint_chord_length"],
                        "source_points": mapped.source_points[i-1:i+1], "source_length_mm": source_lengths[i-1],
                        "thickness_mm": thickness, "width_mm": self.settings.line_width, "base_filament_mm": base_amounts[i-1],
                        "variable_source_widths_mm":path.widths,
                        "volume_scales": scales[i-1:i+1], "mapped_filament_mm": amounts[i-1],
                        "received_roundoff_filament":roundoff_transfers.get(i-1,[]),
                    }
                    if volume_jump is not None and i-1 < len(volume_jump):
                        self._source_calculation['volume_scale_jump_corrected']=bool(volume_jump[i-1])
                        self._source_calculation['volume_scale_jump_reallocation_mm']=float(volume_reallocation[i-1])
                        if volume_jump[i-1]:
                            self._source_calculation['equations'][1]='E_mapped = E_base*min(J_volume_start,J_volume_end) + conserved_volume_scale_jump_reallocation'
                        else:
                            self._source_calculation['equations'][1]='E_mapped = E_base*(J_volume_start + J_volume_end)/2 + conserved_volume_scale_jump_reallocation'
                    if i-1 in recovered:
                        self._source_calculation['equations'][1] = 'E_mapped = sum(original edge filament integrals)'
                        self._source_calculation['resolution_compaction' if recovered[i-1].get('resolution_compaction') else 'height_side_compaction'] = recovered[i-1]
                try:
                    if mapped.thickness_scales is not None and self._curve is None:
                        from .height_profile import print_height_profile
                        from .future_access import local_short_targets, local_access_scope
                        # Only an isolated, complete-wall proof may defer this advisory
                        # lookahead. Real sweeps, support, exit checks and later-contour
                        # access checks remain mandatory. Never defer in the live planner.
                        from .deposition_recovery import TrialAudit
                        defer_local=(getattr(self,'_defer_local_access_in_complete_trial',False)
                                     and getattr(self,'_in_profiled_seam_trial',False)
                                     and isinstance(self.audit,TrialAudit))
                        targets=local_short_targets(points,ends,position,self.settings,path_index) if path.role=='wall' and getattr(path,'front',None) is None and not defer_local else ()
                        with local_access_scope(self,targets):
                            print_height_profile(self,points[i-1],points[i],normals[i-1],normals[i],tangent,
                                                 point_rotary,float(amounts[i-1]),physical_heights[i-1:i+1],scales[i-1:i+1],thickness)
                    elif orbit is not None:
                        endpoint = orbit.candidate(self.kinematics, i/(len(points)-1), points[i],
                                                   normals[i], tangent, self.q)
                        self.print_segment(points[i], normals[i], tangent, point_rotary, float(amounts[i-1]),
                                           checked_endpoint=endpoint)
                    elif raster_route is not None:
                        self.print_segment(points[i], normals[i], tangent, False, float(amounts[i-1]),
                                           checked_endpoint=raster_route.end)
                    else:
                        self.print_segment(points[i], normals[i], tangent, point_rotary, float(amounts[i-1]),
                                           **({"coherent_endpoint":coherent_endpoint} if coherent_endpoint is not None else {}))
                finally:
                    self._source_calculation = None
            if path_state_id is not None and position+1<len(ends):
                self._save_edge_boundary(path_state_id,position+1)
            # Only a completed chronological source edge earns a private wall
            # proof more time. Never renew during an individual failed search.
            progress=getattr(self,'_complete_wall_progress',None)
            if progress is not None:progress(self.audit)
        return True

    def _restore_deposition_batch(self, batch):
        if not batch:
            return
        self.audit.checkpoint()
        points, normals = self.kinematics.part_poses(np.concatenate([item[0] for item in batch]))
        first = 0
        for joints, height, width, affine in batch:
            last = first+len(joints)
            self._deposit_trace(points[first:last], normals[first:last], height, width, affine)
            first = last
        batch.clear()

    def _emit_resume_checkpoint(self, stage, message, *, data, **kwargs):
        # Do not copy old material on every checkpoint. Exact append-only
        # pages are captured before the journal commits the owning boundary.
        from .resume_index import capture_page
        # An inherited page belongs to its original journal, not this cursor.
        data = {k:v for k,v in data.items() if k != 'material_page'}
        if not self.world.assumed_solids and self.world.has_material_geometry():
            data = {**data, 'material_page': capture_page(self.world, self.support,
                                                         self._resume_material_cursor),
                    'resume_pose': {'retracted': self._retracted,
                                    'target_start_normal': self._target_start_normal},
                    'chunk_material_ranges':self._chunk_material_ranges,
                    'chunk_material_spans':self._chunk_material_spans,
                    'task_bead_start':getattr(self,'_resume_task_bead_start',0)}
            self._resume_material_cursor = (len(self.world.centers),len(self.support.beads))
        self.audit.emit(stage, message, data=data, **kwargs)

    @timed('recovery.material_pages')
    def _restore_material_pages(self, resume):
        """Restore accepted physical arrays directly, no historical FK calls."""
        from .resume_index import decode_pages
        if (not getattr(resume,'material_pages',None) or self.world.centers or self.support.beads
                or self.world.assumed_solids):
            return False
        centers, radii, c, axes, halves = decode_pages(resume.material_pages)
        if not resume.material_pages[-1].get('complete_geometry'):
            return False
        # Batched exact range/finite validation of the retained commands.
        for start in range(0,len(resume.instructions),4096):
            self.audit.checkpoint()
            commands = resume.instructions[start:start+4096]
            joints = np.asarray([i.joints for i in commands],dtype=float)
            numbers = np.asarray([[*i.point,*i.normal,i.seconds,i.extrusion] for i in commands],dtype=float)
            if (joints.shape != (len(commands),len(self.q)) or numbers.shape != (len(commands),8)
                    or not np.isfinite(joints).all() or not np.isfinite(numbers).all()
                    or np.any(numbers[:,6]<=0) or np.any(joints<self.kinematics.minimum-1e-7)
                    or np.any(joints>self.kinematics.maximum+1e-7)):
                raise PlanningError('RESUME_INSTRUCTION','Invalid instruction in the saved prefix',instruction=start+1)
        self.world.centers.extend(centers); self.world.radii.extend(radii)
        if len(centers):self.world._include_material(centers,radii)
        self.support.beads.extend(zip(c,axes,halves))
        self.support.finish_bulk_load()
        self.world.register_material_geometry(self.support)
        self._chunk_material_ranges={k:[tuple(x) for x in v] for k,v in resume.checkpoint.get('chunk_material_ranges',{}).items()}
        self._chunk_material_spans={k:tuple(tuple(x) for x in v) for k,v in resume.checkpoint.get('chunk_material_spans',{}).items()}
        commands=[replace(i,bead_height=float(resume.beads[j][0])) if i.kind=='extrude' and i.bead_height is None else i
                  for j,i in enumerate(resume.instructions)]
        self.plan.instructions.extend(commands)
        last=commands[-1]
        self.q=np.asarray(last.joints,dtype=float);self.current_point=np.asarray(last.point,dtype=float)
        pose=resume.checkpoint.get('resume_pose',{})
        self._retracted=bool(pose.get('retracted',False))
        normal=pose.get('target_start_normal')
        self._target_start_normal=None if normal is None else np.asarray(normal,dtype=float)
        # Persist recovered instruction blocks without executing their moves.
        from .instruction_blocks import recipe
        for first in range(0,len(self.plan.instructions),2048):
            self.audit.checkpoint()
            block=self.plan.instructions[first:first+2048]
            self.audit.emit('instruction_cycle','Recovered indexed instruction block',
                            data={'start_index':first,'count':len(block),'block':recipe(block)})
        if len(centers):
            self.audit.record_material(self.world._deposit_index,{'kind':'recovered_occupancy','centers':centers,'radii':radii})
            self.world._deposit_index+=1
        self.plan.stats['indexed_resume_instructions']=len(resume.instructions)
        return True

    @timed('recovery.prefix')
    def _restore_prefix(self, resume):
        if getattr(resume, 'checkpoint', None) and resume.checkpoint.get('edge_position') is not None:
            from .resume_index import validate_edge_progress
            validate_edge_progress(resume.path_state, resume.checkpoint, resume.instructions)
        # Both indexed restoration and FK replay use checkpoint dimensions.
        # Validate the entire prefix before either mutates physical state.
        for index, command in enumerate(resume.instructions):
            if command.kind != 'extrude':
                continue
            try:
                height, width = resume.beads[index]
                valid = (math.isfinite(height) and height > 0
                         and math.isfinite(width) and width > 0)
                if command.bead_height is not None:
                    recorded = command.bead_height
                    valid = (valid and math.isfinite(recorded) and recorded > 0
                             and abs(recorded-height) <= 1e-10 + 1e-11*height)
            except (KeyError, IndexError, TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise PlanningError('RESUME_INSTRUCTION',
                                    'Missing, invalid or inconsistent saved bead dimensions',
                                    instruction=index+1)
        if self._restore_material_pages(resume):
            self._finish_prefix_restore(resume)
            return
        if resume.checkpoint.get('edge_position') is not None:
            raise PlanningError('RESUME_GEOMETRY_MISMATCH','Source-edge resume requires exact saved material state')
        from .instruction_blocks import recipe
        complete_geometry=(self.world.material_geometry is self.support and self.world.has_material_geometry())
        bulk=self.settings.instruction_shortcut_version>=5
        initial_material=len(self.world.centers)
        batch = []
        batch_samples = 0
        if bulk:
            self.world.record_deposits=False
            self.support.bulk_loading=True
        for index, instruction in enumerate(resume.instructions):
            self.audit.checkpoint()
            if instruction.kind=='extrude' and instruction.bead_height is None:
                instruction=replace(instruction,bead_height=float(resume.beads[index][0]))
            q = np.asarray(instruction.joints, dtype=float)
            point = np.asarray(instruction.point, dtype=float)
            numbers = [*q, *point, *instruction.normal, instruction.seconds, instruction.extrusion]
            if q.shape != self.q.shape or point.shape != (3,) or not np.isfinite(numbers).all() or instruction.seconds <= 0:
                raise PlanningError("RESUME_INSTRUCTION", "Invalid instruction in the saved prefix", instruction=index+1)
            self.kinematics.check_limits(q)
            self.plan.instructions.append(instruction)
            if not bulk:
                record = {"index": index, "instruction": asdict(instruction)}
                self.audit.emit("instruction", f"Recovered {instruction.kind}", data=record, visual=record)
            if instruction.kind == "extrude":
                # Rebuild the exact deposited sphere occupancy from accepted
                # moves. Retractions and travel never create material.
                # Checkpoints from before support validation are reproduced
                # through the ordinary planner instead of taking this shortcut.
                thickness, width = resume.beads[index]
                affine = self._affine_deposition(q)
                count = self._motion_sample_count(q, point, self.q, self.current_point) if bulk else 0
                if bulk and count <= 64:
                    if len(batch) == 16 or batch_samples+count > 128:
                        self._restore_deposition_batch(batch)
                        batch_samples = 0
                    u = np.linspace(0, 1, count)[:, None]
                    batch.append((self.q+(q-self.q)*u, thickness, width, affine))
                    batch_samples += count
                else:
                    self._restore_deposition_batch(batch)
                    batch_samples = 0
                    points, normals = self._motion_trace(q, point)
                    self._deposit_trace(points, normals, thickness, width, affine)
            if instruction.kind in ("retract", "unretract"):
                self._retracted = instruction.kind == "retract"
            self.q, self.current_point = q, point
            if instruction.kind=='extrude':self._target_start_normal=np.asarray(instruction.normal).copy()
            if bulk and ((index+1)%2048==0 or index+1==len(resume.instructions)):
                self._restore_deposition_batch(batch)
                batch_samples = 0
                first=(index//2048)*2048
                self.audit.emit('instruction_cycle','Recovered accepted instruction block',
                                data={'start_index':first,'count':index+1-first,'block':recipe(self.plan.instructions[first:index+1])})
                self.audit.emit('resume_progress',f'Restored {index+1:,}/{len(resume.instructions):,} accepted commands',
                                data={'instructions':index+1,'total':len(resume.instructions)})
        if bulk:
            self.support.finish_bulk_load()
            if complete_geometry:self.world.register_material_geometry(self.support)
            self.world.record_deposits=True
            if len(self.world.centers)>initial_material:
                self.audit.record_material(self.world._deposit_index,{'kind':'recovered_occupancy',
                    'centers':np.asarray(self.world.centers[initial_material:]),'radii':np.asarray(self.world.radii[initial_material:])})
                self.world._deposit_index+=1
        self._finish_prefix_restore(resume)

    def _finish_prefix_restore(self,resume):
        self.fallback_count = resume.checkpoint["fallbacks"]
        if resume.checkpoint.get('quality_degradation'):
            quality=dict(resume.checkpoint['quality_degradation'])
            if quality.get('limit_degrees') is not None:
                quality['prefix_limit_degrees']=quality.get('limit_degrees')
            quality.update(limit_degrees=None,override=False,posture_policy='unrestricted')
            self.plan.stats['quality_degradation']=quality
        self.audit.set_state("planner", {"joints": self.q, "point": self.current_point, "context": self._context,
                                        "retracted": self._retracted, "instruction_count": len(self.plan.instructions)})
        self.audit.emit("resume", "Restored the saved pose and deposited material at a verified path boundary",
                        data={"instructions": len(self.plan.instructions), "checkpoint": {k:v for k,v in resume.checkpoint.items() if k!='material_page'}})

    def _install_shortcut_adoption(self, chunk, regions, event):
        # Generators already in flight keep a reference to this list.
        chunk.homogeneity[:] = regions
        self.audit.set_state('homogeneity/'+chunk.id, event['regions'])
        self.audit.emit('shortcut_adoption',
                        'Installed future-only homogeneous instruction certificates',
                        data=event)

    def _poll_shortcut_discovery(self, chunk, path_index, incoming_layer, first_path_of_layer):
        """Never replace already committed paths or mutate geometry in flight.

        A result discovered during a layer starts no earlier than the next
        untouched layer.  This preserves the append-only replay and deposited
        material journal.  A later certificate may still skip many full layers.
        """
        discovery = getattr(self, '_shortcut_discovery', None)
        if discovery is None:
            return
        if not self.settings.fast_slicing:
            return
        discovery.start(self.settings)
        result = discovery.take(chunk.id)
        if result is None or not result:
            return
        from copy import copy
        next_uncommitted = incoming_layer if first_path_of_layer else incoming_layer+1
        accepted = []
        for original in result['regions']:
            candidate = copy(original)
            candidate.first_layer = max(candidate.first_layer, next_uncommitted)
            if candidate.last_layer-candidate.first_layer >= 3:
                accepted.append(candidate)
        if self.settings.instruction_shortcut_version >= 7:
            from .homogeneity import merge_adoption
            accepted = merge_adoption(chunk.homogeneity, result['regions'], next_uncommitted)
        self._install_shortcut_adoption(chunk, accepted, {
            'chunk': chunk.id, 'path_index': path_index, 'first_available_layer': next_uncommitted,
            'regions': [region.record() for region in accepted],
            'virtual_subchunks': result['virtual_subchunks'],
            'committed_prefix_unchanged': True})

    def _numeric_worker_capacity(self):
        if self._verify_prefix is not None or not self.settings.fast_slicing:
            return 0
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        preparation = getattr(self, "_parallel_preparer", None)
        requested = self.settings.parallel_workers
        preparing = requested if preparation is not None and preparation.running else 0
        return max(0, min(requested, cpus-1-preparing))

    @profile_run
    def run(self, selected_chunks=None, chunks=None, resume=None, output=None):
        if self.settings.parallel_slicing and self.settings.parallel_workers > 1 and not multiprocessing.current_process().daemon:
            self.kinematics.numeric_worker_capacity = self._numeric_worker_capacity
        try:
            return self._run(selected_chunks, chunks, resume, output)
        except PlanningError as exc:
            preparation_failure = exc.code.startswith(("FIELD_","GAP_")) or exc.code in {
                "MAPPING_TOLERANCE", "MAPPED_PATH_COLLAPSE", "INVALID_MAPPED_PATH",
                "INVALID_PATH_THICKNESS", "INVALID_PATH_WIDTHS", "INVALID_PATH_EXTRUSION", "INVALID_PATH_NORMAL",
            }
            if preparation_failure:
                self.audit.emit("planning_status", "Geometry preparation stopped; machine printability remains undetermined",
                                level="WARNING", data={"failure_code": exc.code, "phase": "geometry_preparation",
                                "machine_printability": "undetermined", "supports_proven_necessary": False,
                                "instruction_count": len(self.plan.instructions)})
            if exc.code in {"UNSUPPORTED_DEPOSITION", "UNSUPPORTED_MOTION", "FIELD_REQUIRES_SUPPORT", "FIELD_FOLD", "FIELD_SUBSTRATE_CHART", "FIELD_SUBSTRATE_ORDER", "BUILD_DIRECTION_UNREACHABLE", "FLOATING_BODY", "NO_ARRIVAL_ROUTE", "NO_DEPOSITION_ROUTE"}:
                try:
                    if exc.code in {"UNSUPPORTED_DEPOSITION", "UNSUPPORTED_MOTION"}:
                        category = "material_contact"
                        finding = "Material contact failed for the current deposition plan."
                    elif exc.code in {"FIELD_REQUIRES_SUPPORT", "FIELD_FOLD", "FIELD_SUBSTRATE_CHART", "FIELD_SUBSTRATE_ORDER", "FLOATING_BODY"}:
                        category = "geometry_preparation"
                        finding = "The selected geometry preparation stopped before finding a valid build order."
                    else:
                        category = "machine_search"
                        finding = "The bounded machine search found no valid motion for the current path."
                    self.audit.emit("support_analysis",
                                    f"{finding} Scanning exterior overhangs in the original bed orientation as a separate option.",
                                    data={"trigger": exc.code, "category": category,
                                          "instructions_saved": len(self.plan.instructions),
                                          "machine_printability": "undetermined", "supports_proven_necessary": False})
                    support_proposal(self.document.mesh, self.settings, self.audit,
                                     self.world.meshes.get(self.machine.bed), failure=exc)
                except Exception as support_error:
                    self.audit.emit('support_analysis_failure', f"Support proposal could not be built. {support_error}",
                                    level='ERROR', data={"trigger": exc.code, "cause": getattr(support_error, 'code', None)})
            raise
        finally:
            # Always stop child geometry workers before closing the state log,
            # including cancellations and unexpected planning exceptions.
            self.kinematics.close_numeric_workers()
            preparer = getattr(self, "_parallel_preparer", None)
            if preparer is not None:
                preparer.close()
                self._parallel_preparer = None
            discovery = getattr(self, '_shortcut_discovery', None)
            if discovery is not None:
                discovery.close()
                self._shortcut_discovery = None

    def _run(self, selected_chunks=None, chunks=None, resume=None, output=None):
        self.audit.prepared_resume_source = resume.source if resume is not None else None
        with self.audit.scope(evaluation="plan"):
            if resume is not None:
                if resume.selected_chunks is not None:
                    if selected_chunks is not None and set(selected_chunks)!=set(resume.selected_chunks):
                        raise PlanningError('RESUME_CHUNK_SELECTION','The saved isolated chunk selection must be preserved')
                    selected_chunks=resume.selected_chunks
                self.audit.set_state("resumed_from", {"file": str(resume.source), "instructions": len(resume.instructions)})
                # A recovery can itself be terminated before prefix replay.
                # Embed its accepted boundary before reconstructing any work.
                inherited_checkpoint = None if resume.checkpoint is None else {k:v for k,v in resume.checkpoint.items() if k!='material_page'}
                inherited_page=None
                if getattr(resume,'material_pages',None):
                    from .resume_index import decode_pages
                    c,r,b,a,h=decode_pages(resume.material_pages)
                    inherited_page=dict(sphere_start=0,bead_start=0,centers=c,radii=r,bead_centers=b,bead_axes=a,bead_halves=h,complete_geometry=resume.material_pages[-1]['complete_geometry'])
                self.audit.set_state('inherited_resume',{
                    'instructions':[asdict(i) for i in resume.instructions],
                    'shortcut_adoptions':resume.shortcut_adoptions,
                    'checkpoint':inherited_checkpoint,'material_page':inherited_page,'path_state':getattr(resume,'path_state',None),'beads':[[i,*shape] for i,shape in resume.beads.items()],
                    'selected_chunks':resume.selected_chunks,'selection_history':resume.selection_history,
                    'verification_prefix':[asdict(i) for i in resume.verification_prefix]
                                          if resume.verification_prefix is not None else None,
                    'requested_instruction_count':resume.requested_instruction_count})
                if getattr(resume, 'discarded_failed_suffix', 0):
                    self.audit.emit('resume_failed_edge', 'Replanning the incomplete source edge from its exact accepted material boundary',
                                    data={'kept_instructions':len(resume.instructions),
                                          'discarded_virtual_instructions':resume.discarded_failed_suffix,
                                          'failure_code':resume.failure_code})
                verified_target = getattr(resume,'verification_prefix',None)
                if verified_target is not None:
                    self._verification_boundary = len(resume.instructions) if resume.checkpoint is not None else 0
                    self._verify_prefix = verified_target
                    self.audit.emit("resume", "Restoring the nearest exact checkpoint and verifying the selected instruction within its path",
                                    data={"checkpoint_instructions":self._verification_boundary,
                                          "requested_instructions":len(verified_target)})
                elif resume.instructions and resume.checkpoint is None:
                    # Compatibility with older ResumePoint objects.
                    self._verify_prefix = resume.instructions
                    self.audit.emit("resume", "Reproducing the saved instruction prefix before continuing",
                                    data={"instructions": len(resume.instructions)})
            self.audit.emit("machine", "Loaded kinematic chain and component geometry", data={"machine": self.machine.model_dump(), "initial_joints": self.q}, visual={"machine": self.machine.model_dump(), "joints": self.q})
            initial = self.world.check_pose(self.kinematics.forward(self.q))
            if not initial.clear:
                raise PlanningError("INITIAL_COLLISION", initial.reason, pair=initial.pair)
            # Ensure initial attachment footprint is within the declared bed.
            bed_mesh = self.world.meshes.get(self.machine.bed)
            if bed_mesh is not None:
                # The bed frame's z=0 plane is the initial attachment surface.
                # Use its actual polygon (including holes), not its AABB: a
                # square can fit a round bed's box while its corners overhang.
                epsilon = 1e-5
                base = section(self.document.mesh, epsilon)
                support = section(bed_mesh, -epsilon)
                if base.is_empty or support.is_empty or not support.buffer(epsilon).covers(base):
                    raise PlanningError("OUTSIDE_BED", "The initial footprint is not supported by the bed geometry at its z=0 build plane", footprint_area=base.area, supported_area=support.area)
            if self._virtual_substrate is not None:
                # A worker's virtual bed is the REAL curved parent surface,
                # transformed from child attachment coordinates into the
                # original part frame. The physical printer bed and machine
                # kinematic chain are unchanged. This assumption is allowed
                # only in an isolated candidate plan, never production output.
                if not self.plan.preview or chunks is None or len(chunks) != 1 or chunks[0].parent is None:
                    raise PlanningError('ISOLATION_SCOPE', 'Virtual substrates are limited to one attached preview chunk')
                self.support.substrates.append(self._virtual_substrate)
                self.world.assume_solid(self._virtual_substrate, 'virtual-parent-'+chunks[0].id)
                if hasattr(self, '_parallel_bead_records'):
                    self._parallel_material_prefix = len(self.world.centers)
                self.audit.emit('virtual_attachment', 'Isolated machine planner sees the curved parent surface as its substrate',
                                data={'chunk':chunks[0].id,'parent':chunks[0].parent,
                                      'attachment_frame':chunks[0].to_part.tolist(),
                                      'substrate':'actual parent solid; no flattening'})
            if chunks is None:
                with self.audit.scope(evaluation="decomposition"):
                    chunks = decompose(self.document.mesh, self.settings, self.audit)
            self.audit.set_state("chunks", [{"id": c.id, "parent": c.parent, "after":c.after,
                                           "source_id":c.source_id,"internal_bottom":c.internal_bottom,
                                           "internal_top":c.internal_top,"layer_offset":c.layer_offset,
                                           "frame": c.to_part, "support": c.support_points,
                                           "vertices": c.mesh.vertices, "faces": c.mesh.faces} for c in chunks])
            certificate = certify_chunks(chunks, self.document.mesh, self.settings, self.audit)
            from .preparation import classify_chunk
            for chunk in chunks:
                chunk.classification = classify_chunk(chunk, self.settings)
                chunk.homogeneity = []
                if (self.settings.instruction_shortcut_version >= 7 and (self.settings.fast_slicing
                        or (resume is not None and resume.checkpoint is not None
                            and any(b['chunk']==chunk.id for b in resume.checkpoint.get('path_blocks', []))))
                        and self.settings.backend == 'builtin' and not chunk.classification['field']):
                    from .homogeneity import leading_region
                    try:
                        chunk.homogeneity[:] = leading_region(chunk.mesh, self.settings, self.audit)
                    except PlanningError as exc:
                        if exc.code != 'OPEN_CONTOUR':
                            raise
                        self.audit.emit('shortcut_prefix_declined', 'Immediate section proof needs ordinary geometry',
                                        level='DEBUG', data={'chunk': chunk.id, 'reason': str(exc)})
                    if chunk.homogeneity:
                        self.audit.set_state('homogeneity/'+chunk.id, [r.record() for r in chunk.homogeneity])
                        self.audit.emit('shortcut_prefix_ready', 'Certified leading section before first path',
                                        data={'chunk':chunk.id, 'regions':[r.record() for r in chunk.homogeneity]})
            # Earlier path versions used homogeneous representatives and entry
            # ordering with the switch off. Preserve their saved path hashes.
            # The original synchronous whole-chunk scan delayed ALL deposition
            # before creating the first path.  Shortcut discovery is now a
            # separate, independent process; each immutable local mesh is
            # divided into homogeneous and variable virtual Z subchunks.
            from .shortcut_discovery import ShortcutDiscovery
            self._shortcut_discovery = (ShortcutDiscovery(chunks, self.settings, self.audit)
                                        if resume is None else None)
            for chunk in chunks:
                self.audit.emit("chunk_classification", "Classified the chunk's contour and substrate",
                                data=chunk.classification, level="DEBUG")
            if selected_chunks is not None:
                selected = set(selected_chunks)
                eligible = {r["id"] for r in certificate["chunks"] if r["eligible"]}
                if not selected or not selected <= eligible:
                    raise PlanningError("CHUNK_TEST_INELIGIBLE", "Select certified independent chunks for isolated testing", selected=list(selected), eligible=list(eligible))
                self.plan.preview = True
                # The substrate is the known final parent geometry, not a
                # fabricated deposition history. Its solid envelope is included
                # in collision checks before any selected chunk is planned.
                prerequisites = {p for r in certificate["chunks"] if r["id"] in selected for p in r["prerequisites"]}-selected
                for chunk in chunks:
                    if chunk.id in prerequisites:
                        solid = chunk.mesh.copy(); solid.apply_transform(chunk.to_part)
                        self.world.assume_solid(solid, chunk.id)
                        self.support.substrates.append(solid)
                self.audit.set_state("chunk_test", {"testing_only": True, "selected": sorted(selected), "assumed_supports": sorted(prerequisites)})
                self.audit.emit("chunk_test", "Isolated chunk test: prerequisite solids assumed complete; printer export disabled", data={"selected": sorted(selected), "supports": sorted(prerequisites)})
                chunks = [c for c in chunks if c.id in selected]
            # Independent children can now run the *entire* machine planner
            # against the exact curved parent substrate in separate workers.
            # The result is a fixed joint-program candidate; the owner alone
            # validates actual previously-deposited material and commits it.
            # A resume keeps its recorded scheduling and geometry hash order.
            instruction_preplan = bool(self.settings.parallel_slicing
                                       and not getattr(self.settings,'strict_cone_tip_clearance',False)
                                       and self.settings.backend == 'builtin'
                                       and resume is None and selected_chunks is None
                                       and any(c.parent and c.substrate is not None for c in chunks))
            streaming = bool(instruction_preplan or
                             (self.settings.parallel_slicing and not self.settings.geometry_preflight))
            physical_meshes = ({name: {'vertices': mesh.vertices, 'faces': mesh.faces}
                                for name, mesh in self.world.meshes.items()}
                               if instruction_preplan else None)
            waiting = resume.checkpoint if resume is not None else None
            saved_blocks = waiting.get('path_blocks', []) if waiting else []
            saved_block_chunks = {block['chunk'] for block in saved_blocks}
            live_replay_chunks = set(saved_block_chunks)
            replay_adoptions = {}
            # A certified representative can change polygon ordering even
            # where the physical slice is equivalent. Replay its installation
            # at the recorded path, after the same path was already prepared.
            if resume is not None:
                from collections import defaultdict
                from copy import copy
                from .homogeneity import homogeneous_regions
                adoptions_by_chunk = defaultdict(list)
                for event in resume.shortcut_adoptions:
                    adoptions_by_chunk[event['chunk']].append(event)
                # These chunks change their section representative after path
                # generation has started. A worker's immutable copy cannot
                # observe each recorded adoption at its exact path boundary.
                live_replay_chunks.update(adoptions_by_chunk)
                for replay_chunk in chunks:
                    events = adoptions_by_chunk[replay_chunk.id]
                    if (self.settings.fast_slicing or
                            self.settings.layer_section_version < 3 or
                            replay_chunk.id in saved_block_chunks or events):
                        regions = homogeneous_regions(replay_chunk.mesh, self.settings, self.audit)
                        if events:
                            known = list(replay_chunk.homogeneity)
                            for event in events:
                                accepted = []
                                for original in regions:
                                    region = copy(original)
                                    region.first_layer = max(region.first_layer, event['first_available_layer'])
                                    if region.last_layer-region.first_layer >= 3:
                                        accepted.append(region)
                                if self.settings.instruction_shortcut_version >= 7:
                                    from .homogeneity import merge_adoption
                                    accepted = merge_adoption(known, regions, event['first_available_layer'])
                                    known = accepted
                                if [r.record() for r in accepted] != event['regions']:
                                    raise PlanningError('RESUME_GEOMETRY_MISMATCH',
                                                        'The saved homogeneous section certificate changed',
                                                        chunk=replay_chunk.id)
                                replay_adoptions[(replay_chunk.id, event['path_index'])] = (accepted, event)
                        elif self.settings.instruction_shortcut_version < 7:
                            replay_chunk.homogeneity[:] = regions
                        self.audit.set_state('homogeneity/'+replay_chunk.id,
                            [r.record() for r in replay_chunk.homogeneity])
            # A previously accepted block must regenerate its original live
            # cursor, even if shortcut slicing is disabled for new commands.
            historical_geometry = {}
            geometry_source = resume.source if resume else None
            if resume is None and selected_chunks is None and not self._prepared_override and self.settings.backend == 'builtin':
                from .historical_preparation import recover_historical_geometry
                eligible_history = {r["id"] for r in certificate["chunks"] if r.get("preparation_eligible", r["eligible"])}
                historical_geometry, geometry_source = recover_historical_geometry(
                    [c for c in chunks if c.id in eligible_history], self.settings, self.audit)
                self.audit.prepared_resume_source = geometry_source
            worker_chunks = [chunk for chunk in chunks if chunk.id not in live_replay_chunks
                             and chunk.id not in historical_geometry]
            self._parallel_preparer = prepare_parallel(
                worker_chunks, self.settings, self.audit, certificate, stream=streaming,
                machine=self.machine if instruction_preplan else None,
                document=self.document if instruction_preplan else None,
                component_meshes=physical_meshes,
                resume_source=geometry_source)
            self._parallel_instruction_mode = bool(
                self._parallel_preparer is not None and
                getattr(self._parallel_preparer, 'machine_preplanning', False))
            # A geometry cache hit may remove every attached worker, but must
            # not change the dependency/order policy of the original full-machine
            # preparation. In particular, a layer-batched parent cannot use its
            # certified whole-section instruction cursor. Keep actual worker
            # availability separate from the ordering policy (preflight and
            # worker insertion still require a real producer).
            from .layer_schedule import atomic_chunk_schedule
            self._atomic_chunk_schedule = atomic_chunk_schedule(
                instruction_preplan, self._parallel_instruction_mode, historical_geometry)
            self.audit.emit('schedule_policy', 'Selected dependency-safe chunk scheduling',
                            data={'atomic_chunks': self._atomic_chunk_schedule,
                                  'worker_motion_available': self._parallel_instruction_mode,
                                  'historical_geometry_chunks': sorted(historical_geometry)})
            if streaming:
                prepared = dict(historical_geometry)
            else:
                prepared = {**historical_geometry, **(self._parallel_preparer or {})}
                self._parallel_preparer = None
            defer_fields=self.settings.instruction_shortcut_version>=5 and not self.settings.geometry_preflight
            if self.settings.geometry_preflight and self._parallel_instruction_mode:
                # Respect explicit preflight: root and unassigned chunk paths
                # are fully prepared before the first real deposition; all
                # attached worker plans must also finish before any commit.
                pending_preflight = [c for c in chunks
                                     if c.id not in self._parallel_preparer.selected and c.id not in historical_geometry]
                prepared = prepare_remaining(pending_preflight,self.settings,self.audit,
                                             prepared,geometry_source)
                for attached in chunks:
                    if attached.id in self._parallel_preparer.selected:
                        self._parallel_preparer.wait_for(attached.id)
            else:
                prepared = prepare_remaining([] if defer_fields or self._parallel_preparer else [c for c in chunks if c.id not in historical_geometry],
                                             self.settings,self.audit,prepared,geometry_source)
            material_area = np.pi*(self.machine.filament_diameter/2)**2
            from .future_access import contour_access_scope
            checkpoints = self.settings.record_state or self.settings.record_replay or waiting is not None
            digest = hashlib.sha256()
            path_blocks = []
            if checkpoints:
                # A checkpoint must also use the collision geometry from its
                # original machine, including custom component meshes.
                digest.update(self.machine.model_dump_json().encode())
                if self.plan.preview:
                    digest.update(b'isolated-chunk-preview')
                    hash_array(digest,self.document.mesh.vertices,'<f8')
                    hash_array(digest,self.document.mesh.faces,'<i8')
                    digest.update(json.dumps(sorted(selected_chunks)).encode())
                for name, mesh in sorted(self.world.meshes.items()):
                    digest.update(name.encode())
                    hash_array(digest, mesh.vertices, "<f8")
                    hash_array(digest, mesh.faces, "<i8")
            from .layer_schedule import SiblingScheduler
            recovery_cache = None
            def get_paths(chunk):
                nonlocal prepared, recovery_cache
                if chunk.id in self._prepared_override:
                    return read_paths(self._prepared_override[chunk.id])
                if chunk.id in historical_geometry:
                    return read_paths(historical_geometry[chunk.id])
                if geometry_source is not None:
                    # A resumed chunk can have its exact original geometry
                    # archived in the source run. Prefer the strict keyed
                    # cache; if dependency versions changed the recorded
                    # archive SHA still identifies the saved prefix geometry.
                    # The saved-boundary path digest below independently
                    # verifies every path before accepting the prefix.
                    from .prepared_cache import (PreparedCache, _copy_verified,
                                                 resume_lineage_indexes)
                    if recovery_cache is None:
                        recovery_cache = PreparedCache(
                            self.settings, self.audit.directory, geometry_source)
                    directory = self.audit.directory / 'prepared'
                    directory.mkdir(exist_ok=True)
                    target = directory / (chunk.id + '.snpaths')
                    if recovery_cache.reuse(chunk, target):
                        self.audit.emit('prepared_recovery',
                                        'Recovered verified prepared chunk geometry',
                                        data={'chunk':chunk.id,
                                              'resume_geometry_source':True})
                        return read_paths(target)
                    entry = recovery_cache.previous.get(chunk.id)
                    if (isinstance(entry, dict)
                            and isinstance(entry.get('key'), str)
                            and _copy_verified(entry, entry['key'],
                                               recovery_cache.source, target,
                                               recovery_cache, check_index=False)):
                        # Publish the recovered archive under the current index
                        # so a later resume from this run can reuse it too.
                        recovery_cache.record(chunk, target)
                        self.audit.emit('prepared_recovery',
                                        'Recovered recorded source-run geometry for the saved prefix',
                                        data={'chunk':chunk.id,
                                              'resume_geometry_source':True,
                                              'recorded_archive_sha256':entry.get('sha256')})
                        return read_paths(target)
                    if recovery_cache.source is not None:
                        # A killed resumed run may not have published its own
                        # index, even though its saved session names the run
                        # that wrote the verified prefix archives. Follow that
                        # resumed_from lineage before regenerating geometry.
                        for run, entries in resume_lineage_indexes(geometry_source):
                            entry = entries.get(chunk.id)
                            if (not isinstance(entry, dict)
                                    or not isinstance(entry.get('key'), str)):
                                continue
                            if _copy_verified(entry, entry['key'], run, target,
                                              recovery_cache, check_index=False):
                                recovery_cache.record(chunk, target)
                                self.audit.emit(
                                    'prepared_recovery',
                                    'Recovered recorded ancestor-run geometry for the saved prefix',
                                    data={'chunk':chunk.id,
                                          'resume_geometry_source':True,
                                          'ancestor_run':run.name,
                                          'recorded_archive_sha256':entry.get('sha256')})
                                return read_paths(target)
                if chunk.id in live_replay_chunks:
                    return chunk_paths(chunk, self.settings, self.audit)
                if self._parallel_preparer is not None:
                    self._parallel_preparer.drain()
                    if chunk.id in self._parallel_preparer.selected:
                        return self._parallel_preparer.iter_paths(chunk.id)
                if defer_fields or self._parallel_preparer is not None:
                    prepared=prepare_remaining([chunk],self.settings,self.audit,prepared,
                                               geometry_source)
                return read_paths(prepared[chunk.id]) if chunk.id in prepared else chunk_paths(chunk,self.settings,self.audit)
            scheduler=SiblingScheduler(self,chunks,get_paths,resume.selection_history if resume else ())
            path_counts=dict(waiting.get('chunk_counts',{})) if waiting else {}
            for task in scheduler:
                if getattr(self, '_shortcut_discovery', None) is not None:
                    self._shortcut_discovery.start(self.settings)
                if self._parallel_preparer is not None:
                    self._parallel_preparer.drain()
                chunk=task.chunk
                compact_chunk = bool(self.settings.fast_slicing and self.settings.instruction_shortcut_version >= 3
                                     and chunk.homogeneity and not self.plan.preview and task.whole)
                # Ordinary validated instructions are visible immediately. Only
                # a *certified and already-written* repeated instruction block
                # jumps the viewport in one atomic event. Never conceal a
                # chunk's early layers just because it may later use copying.
                with self.audit.scope(chunk=chunk.id, chunk_frame=chunk.to_part.tolist(), evaluation="chunk",
                                      shortcut_chunk=False, certified_shortcut_available=compact_chunk):
                    chunk_start = len(self.plan.instructions)
                    chunk_bead_start = len(self.support.beads)
                    self._resume_task_bead_start=chunk_bead_start
                    self._bulk_cycles = []
                    if compact_chunk:
                        self.audit.emit('chunk_begin', f'Preparing repeating sections of {chunk.id}',
                                        data={'chunk': chunk.id, 'regions': [r.record() for r in chunk.homogeneity]})
                    self._context["chunk"] = chunk.id
                    path_count = path_counts.get(chunk.id,0)
                    from .instruction_shortcuts import InstructionShortcuts, PathCursor
                    shortcuts = InstructionShortcuts(self, chunk)
                    cursor = task.cursor
                    # The worker has already calculated the actual joint
                    # program against the child's own curved parent surface.
                    # Use the worker's complete accepted instruction/material
                    # archive. At insertion check only printed-parent anchors,
                    # then establish a physical transition and commit as one
                    # block; never resweep or replan worker deposition moves.
                    if (self._parallel_instruction_mode and task.whole
                            and waiting is None and self._parallel_preparer is not None
                            and chunk.id in self._parallel_preparer.selected):
                        from .isolated_motion import incorporate, MotionReuseDeclined
                        archive = self._parallel_preparer.motion_results.get(chunk.id)
                        if archive is None:
                            self._parallel_preparer.use_ordered_motion(chunk.id)
                            self.audit.emit('parallel_motion_deferred',
                                'Planning from available mapped layers while independent preparation continues',
                                data={'chunk':chunk.id, 'phase':'ordered_machine_planning',
                                      'worker_motion_finished':chunk.id in self._parallel_preparer.motion_unavailable})
                        if archive is not None:
                            prepared_geometry = self._parallel_preparer.results[chunk.id]
                            try:
                                # A declined speculative candidate is an
                                # expected conservative fallback, NOT a job
                                # failure. Keep it outside Audit.scope, whose
                                # exception handler persists a fatal failure.
                                self.audit.emit('parallel_motion_check',
                                    'Matching printed predecessor to the worker pseudo-bed anchors',
                                    data={'chunk':chunk.id}, level='DEBUG')
                                command_count, _, last, copied_beads, printed_sources = incorporate(
                                    self, chunk, archive, prepared_geometry)
                            except MotionReuseDeclined as exc:
                                self.audit.emit('parallel_motion_declined',
                                    'Isolated copy unavailable; reuse prepared geometry for ordered planning',
                                    level='WARNING', data={'chunk':chunk.id,
                                                           'reason':str(exc)})
                            else:
                                final_contour = -1
                                for path_index, (path, mapped) in cursor:
                                    if checkpoints:
                                        hash_prepared_path(digest, chunk, path, mapped)
                                    if (path.layer, path_index) in printed_sources:
                                        path_count += 1
                                    final_contour = path_index
                                path_counts[chunk.id] = path_count
                                if checkpoints:
                                    self._emit_resume_checkpoint('resume_checkpoint',
                                        'Completed committed independent instruction block',
                                        level='DEBUG', data={
                                            'version':3,'chunk':chunk.id,
                                            'contour':final_contour,
                                            'instructions':len(self.plan.instructions),
                                            'path_hash':digest.hexdigest(),
                                            'beads':copied_beads, 'printable_paths':path_count,
                                            'fallbacks':self.fallback_count,
                                            'path_blocks':path_blocks,
                                            'schedule_count':len(scheduler.history),
                                            'chunk_counts':dict(path_counts),
                                            'quality_degradation':self.plan.stats.get('quality_degradation')})
                                self._chunk_material_ranges.setdefault(chunk.id, []).append(
                                    (chunk_bead_start, len(self.support.beads)))
                                self._chunk_material_spans[chunk.id] = tuple(
                                    self._chunk_material_ranges[chunk.id])
                                self.audit.emit('parallel_machine_applied',
                                    f'Finished instructions for {chunk.id} replace worker geometry indicators',
                                    data={'chunk':chunk.id,'instructions':command_count},
                                    visual={'parallel_preparation':{
                                        'slot':self._parallel_preparer.chunk_slots[chunk.id],
                                        'chunk':chunk.id, 'action':'committed'}})
                                self.audit.emit('chunk_complete',
                                    f'Committed {chunk.id} from isolated machine instructions',
                                    data={'chunk':chunk.id,
                                          'instructions':len(self.plan.instructions),
                                          'first_instruction':chunk_start,
                                          'already_indexed':True},
                                    visual={'instruction':asdict(last)})
                                continue
                    previous_layer = None
                    for path_index, (path, mapped) in cursor:
                        if getattr(self, '_shortcut_discovery', None) is not None:
                            self._poll_shortcut_discovery(chunk, path_index, path.layer,
                                                          previous_layer != path.layer)
                        adoption = replay_adoptions.get((chunk.id, path_index))
                        if adoption is not None:
                            self._install_shortcut_adoption(chunk, *adoption)
                        previous_layer = path.layer
                        if self._parallel_preparer is not None:
                            self._parallel_preparer.drain(48)
                        self._contour_fallback = False
                        saved_block = next((b for b in saved_blocks if b['chunk'] == chunk.id
                                            and b['first_contour'] == path_index), None) if waiting else None
                        if saved_block is not None:
                            if (not cursor.can_skip or path.layer != saved_block['first_layer']
                                    or not any(r.record() == saved_block['region'] for r in chunk.homogeneity)):
                                raise PlanningError('RESUME_GEOMETRY_MISMATCH', 'The saved homogeneous section interval changed')
                            cursor.skip_layers(saved_block)
                            hash_path_block(digest, saved_block)
                            path_blocks.append(saved_block)
                            if (chunk.id, saved_block['last_contour']) == (waiting['chunk'], waiting['contour']):
                                if digest.hexdigest() != waiting['path_hash']:
                                    raise PlanningError('RESUME_GEOMETRY_MISMATCH', 'The saved section template changed')
                                self._context.update(layer=saved_block['last_layer'], role=saved_block['last_role'])
                                self._restore_prefix(resume)
                                chunk_bead_start=waiting.get('task_bead_start',chunk_bead_start)
                                self._resume_task_bead_start=chunk_bead_start
                                path_count = waiting['printable_paths']
                                waiting = None
                                self._emit_resume_checkpoint('resume_checkpoint', 'Restored instruction block boundary', level='DEBUG',
                                                data={**resume.checkpoint, 'beads': [[i, *shape] for i, shape in resume.beads.items()]})
                            continue
                        if waiting is None:
                            result = shortcuts.try_copy((path_index, (path, mapped)), cursor)
                            if result is not None:
                                if result.path_block is not None:
                                    block = result.path_block
                                    hash_path_block(digest, block)
                                    path_blocks.append(block)
                                    path_count += block['path_count']
                                    final_index, final_layer = block['last_contour'], block['last_layer']
                                else:
                                    for copied_index, (copied_path, copied_map) in result.paths:
                                        if checkpoints:
                                            hash_prepared_path(digest, chunk, copied_path, copied_map)
                                    path_count += len(result.paths)
                                    final_index, (final_path, _) = result.paths[-1]
                                    final_layer = final_path.layer
                                if checkpoints:
                                    with self.audit.scope(layer=final_layer, contour=final_index):
                                        self._emit_resume_checkpoint("resume_checkpoint", "Completed instruction shortcut boundary", level="DEBUG",
                                                        data={"version": 3, "chunk": chunk.id, "contour": final_index,
                                                              "instructions": len(self.plan.instructions), "path_hash": digest.hexdigest(),
                                                              "beads": result.beads, "printable_paths": path_count,
                                                              "fallbacks": self.fallback_count, 'path_blocks': path_blocks,
                                                              'schedule_count':len(scheduler.history),'chunk_counts':{**path_counts,chunk.id:path_count},
                                                              'quality_degradation':self.plan.stats.get('quality_degradation')})
                                continue
                        if checkpoints:
                            hash_prepared_path(digest, chunk, path, mapped)
                        if waiting is not None:
                            if (chunk.id, path_index) != (waiting["chunk"], waiting["contour"]):
                                continue
                            current_hash = digest.hexdigest()
                            if current_hash != waiting["path_hash"]:
                                raise PlanningError(
                                    "RESUME_GEOMETRY_MISMATCH",
                                    "Regenerated paths differ from the saved recovery boundary.",
                                    phase="geometry_recovery", chunk=chunk.id, contour=path_index,
                                    saved_instruction_count=waiting["instructions"],
                                    expected_path_hash=waiting["path_hash"], actual_path_hash=current_hash)
                            self._context.update(layer=path.layer, role=path.role)
                            self._restore_prefix(resume)
                            chunk_bead_start=waiting.get('task_bead_start',chunk_bead_start)
                            self._resume_task_bead_start=chunk_bead_start
                            path_count = waiting["printable_paths"]
                            partial=waiting.get('edge_position') is not None
                            inherited={**resume.checkpoint,"beads":[[i,*shape] for i,shape in resume.beads.items()]}
                            waiting = None
                            if partial:
                                self.audit.emit('resume_path_state','Recovered prepared source path',level='DEBUG',data=resume.path_state)
                                self._emit_resume_checkpoint('resume_edge_checkpoint','Restored source-edge boundary',level='DEBUG',data=inherited)
                                self._resume_path_boundary={k:v for k,v in inherited.items() if k not in
                                    ('material_page','resume_pose','path_runtime','edge_position','path_state_id','beads','instructions')}
                                try:
                                    with self.audit.scope(layer=path.layer,contour=path_index,evaluation='toolpath'):
                                        with contour_access_scope(self, cursor, chunk, path, mapped, task.whole):
                                            self._continue_saved_edges(chunk,resume,path_index, prepared=(path, mapped, material_area))
                                    path_count+=1
                                    self._emit_resume_checkpoint('resume_checkpoint','Completed recovered source path',level='DEBUG',
                                        data={**self._resume_path_boundary,'instructions':len(self.plan.instructions),'beads':self._path_beads,
                                              'printable_paths':path_count,'fallbacks':self.fallback_count,
                                              'chunk_counts':{**path_counts,chunk.id:path_count},'quality_degradation':self.plan.stats.get('quality_degradation')})
                                finally:self._resume_path_boundary=None
                            else:
                                self._emit_resume_checkpoint("resume_checkpoint", "Restored path boundary", level="DEBUG",data=inherited)
                            continue
                        with self.audit.scope(layer=path.layer, contour=path_index, evaluation="toolpath"):
                            shortcuts.observe(path_index, path, mapped)
                            self._resume_path_boundary=({"version":3,"chunk":chunk.id,"contour":path_index,
                                "path_hash":digest.hexdigest(),"printable_paths":path_count,"fallbacks":self.fallback_count,
                                "path_blocks":path_blocks,"schedule_count":len(scheduler.history),
                                "chunk_counts":{**path_counts,chunk.id:path_count}} if checkpoints else None)
                            try:
                                with contour_access_scope(self, cursor, chunk, path, mapped, task.whole):
                                    printable = self._plan_path(chunk, path, mapped, material_area, path_index)
                            finally:
                                self._resume_path_boundary=None
                            if printable:
                                path_count += 1
                            shortcuts.observed_beads(printable)
                            if checkpoints:
                                self._emit_resume_checkpoint("resume_checkpoint", "Completed path boundary", level="DEBUG",
                                                data={"version": 3, "chunk": chunk.id, "contour": path_index,
                                                      "instructions": len(self.plan.instructions), "path_hash": digest.hexdigest(),
                                                      "beads": self._path_beads,
                                                      "printable_paths": path_count, "fallbacks": self.fallback_count,
                                                      'path_blocks': path_blocks,'schedule_count':len(scheduler.history),
                                                      'chunk_counts':{**path_counts,chunk.id:path_count},
                                                      'quality_degradation':self.plan.stats.get('quality_degradation')})
                    path_counts[chunk.id]=path_count
                    if waiting is None and len(self.support.beads) > chunk_bead_start:
                        self._chunk_material_ranges.setdefault(chunk.id, []).append(
                            (chunk_bead_start, len(self.support.beads)))
                    if task.final and waiting is None:
                        self._chunk_material_spans[chunk.id] = tuple(
                            self._chunk_material_ranges.get(chunk.id, ()))
                    if task.final and waiting is None and path_count == 0:
                        raise PlanningError("UNPRINTABLE_THIN_CHUNK", "No deposition paths fit inside a chunk at the selected line width", chunk=chunk.id, bounds=chunk.mesh.bounds)
                    if task.final and waiting is None and len(self.plan.instructions)>chunk_start:
                        self.audit.emit('chunk_complete', f'Completed {chunk.id}; advancing to the next chunk',
                                        data={'chunk': chunk.id, 'instructions': len(self.plan.instructions),
                                              'first_instruction': chunk_start, 'already_indexed': True},
                                        visual={'instruction': asdict(self.plan.instructions[-1])})
            if waiting is not None:
                raise PlanningError("RESUME_BOUNDARY_MISSING", "The saved path boundary no longer exists in the regenerated geometry")
            if not any(i.kind == "extrude" for i in self.plan.instructions):
                raise PlanningError("EMPTY_PLAN", "No deposition instructions were generated")
            self._retract()
            if self._verify_prefix is not None:
                raise PlanningError("RESUME_PREFIX_SHORT", "The regenerated job ended before the requested instruction")
            # The last deposited material may not have been present during
            # the incoming sweep. Recheck the actual terminal machine pose.
            terminal = self.world.check_pose(self.kinematics.forward(self.q), self.current_point)
            if not terminal.clear:
                raise PlanningError('FINAL_POSE_COLLISION', 'The final machine pose intersects the completed build or machine',
                                    pair=terminal.pair, reason=terminal.reason)
            self.plan.complete = True
            self.plan.stats.update({"instructions": len(self.plan.instructions), "chunks": len(chunks), "seconds": sum(i.seconds for i in self.plan.instructions), "filament_mm": sum(max(0, i.extrusion) for i in self.plan.instructions if i.kind == "extrude"), "rotary_segments": sum(i.kind == "extrude" and i.mode == "rotary" for i in self.plan.instructions), "conventional_segments": sum(i.kind == "extrude" and i.mode == "conventional" for i in self.plan.instructions), "fallbacks": self.fallback_count, "collision_check": "sampled conservative component envelopes and deposited-bead occupancy; certified translated cycles where eligible", "search": "bounded multistart local optimization; not a proof of global optimality"})
            self.plan.stats["testing_only"] = self.plan.preview
            self.plan.stats.update(algorithm_revision=ALGORITHM_REVISION, algorithm_change_log=ALGORITHM_CHANGE_LOG)
            self.plan.stats['collision_index']={'spheres':len(self.world.centers),'kd_blocks':len(self.world._index_blocks),
                                               'points_indexed_in_total':self.world.index_build_points}
            self.plan.stats["deposition_support"] = {"version": 1, "checked": True, "sample_spacing_mm": self.support.spacing,
                                                    "max_bridge_span_mm": self.settings.max_bridge_span}
            if not self.plan.preview:
                from .export import export_program
                stem = re.sub(r"[^\w. -]", "_", Path(self.document.source).stem).strip(" .")[:100] or "part"
                output = allowed_path(output if output else self.audit.output_directory/f"{stem}-{self.audit.run_id}.snjob")
                self.plan.stats["output_path"] = str(output)
                try:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    export_program(self.plan, output)
                    # Always accompany proprietary jobs with mapped standard
                    # joint-coordinate G-code when the machine supplies a
                    # complete, unambiguous controller-axis mapping.
                    if output.suffix.lower() not in ('.gcode','.nc'):
                        from .export import export_gcode_sidecar
                        self.plan.stats['gcode_output']=export_gcode_sidecar(self.plan,output)
                except OSError as exc:
                    self.plan.complete = False
                    raise PlanningError("OUTPUT_STORAGE", "Could not save the sliced program. Choose a writable output directory and resume.", path=str(output), cause=str(exc)) from exc
            self.audit.emit("complete", "Chunk test complete" if self.plan.preview else "Slicing complete", data=self.plan.stats)
            return self.plan
