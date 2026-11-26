"""Isolated chunk plans with precomputed material and rapid attachment insertion.

Workers plan complete joint/extrusion instructions against the original curved
parent surface and serialize their own accepted deposition geometry. Once the
ordered parent is printed, the owner checks attachment contact at *all* saved
interface anchor points, creates a feasible approach to the saved joint pose,
and installs the immutable instructions and precomputed bead geometry as one
block. It never replays per-instruction IK, collision sweeps or support searches.

An attachment contact certificate is finite-resolution evidence, NOT an exact
mathematical proof about later siblings, machine tolerances, or every possible
intervening obstruction. The approach must still be collision checked. Without
matching anchors or a legal approach the complete candidate is discarded and
ordered planning is used. No physical verification is silently suppressed in
the worker; that is where the expensive plan is computed.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import zipfile
import time
import io

import numpy as np
import trimesh

from .audit import Audit, PlanningError
from .math3d import PATH_POSITION_EPSILON, transform_points

SCHEMA = 1   # Retain reader compatibility with v14/v15 motion archives.
MATERIAL_SCHEMA = 1
MAX_COMMANDS = 1_000_000
MAX_SPHERES = 5_000_000
MAX_BEADS = 2_000_000


class MotionReuseDeclined(Exception):
    """Fail closed: retry global planning from preserved geometry, not a bad copy."""
    code = 'MOTION_REUSE_DECLINED'


def check_speculative_budget(checkpoint, deadline, clock=time.monotonic):
    checkpoint()
    if clock() >= deadline:
        raise MotionReuseDeclined('Isolated machine-instruction search exhausted its '
                                  '180-second speculative CPU/wall budget; mapped geometry remains usable')


def check_speculative_opportunity(geometry_backlog):
    if geometry_backlog is not None and geometry_backlog.is_set():
        raise MotionReuseDeclined('Unassigned geometry takes priority over optional isolated machine planning')


def check_ordered_motion(event):
    if event is not None and event.is_set():
        raise MotionReuseDeclined('The ordered planner already took this chunk')


def _array_hash(digest, array):
    data = np.ascontiguousarray(array)
    digest.update(data.dtype.str.encode())
    digest.update(str(data.shape).encode())
    digest.update(data.tobytes())


def chunk_fingerprint(chunk):
    digest = sha256()
    for item in (chunk.mesh.vertices, chunk.mesh.faces, chunk.to_part,
                 chunk.support_points):
        _array_hash(digest, item)
    if chunk.substrate is not None:
        _array_hash(digest, chunk.substrate.vertices)
        _array_hash(digest, chunk.substrate.faces)
    digest.update(str(chunk.parent).encode())
    digest.update(str((chunk.internal_bottom, chunk.internal_top,
                       chunk.layer_offset)).encode())
    return digest.hexdigest()


def virtual_parent(chunk, settings):
    """Use the original *curved* parent surface and original rigid attachment."""
    if chunk.parent is None or chunk.substrate is None:
        raise MotionReuseDeclined('Chunk has no resolved parent surface')
    vertices = np.asarray(chunk.support_points, dtype=float)
    matrix = np.asarray(chunk.to_part, dtype=float)
    if (len(vertices) < 3 or vertices.shape[1:] != (3,) or
        not np.isfinite(vertices).all() or matrix.shape != (4, 4)
        or not np.isfinite(matrix).all() or
        not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-8)
        or np.linalg.det(matrix[:3, :3]) < 1-1e-8):
        raise MotionReuseDeclined('Attachment is not a certified rigid surface')
    parent = chunk.substrate.copy()
    parent.apply_transform(matrix)
    contact = transform_points(matrix, vertices)
    _, distances, _ = trimesh.proximity.closest_point(parent, contact)
    tolerance = max(1e-4, settings.chord_tolerance*.2)
    if not np.isfinite(distances).all() or np.max(distances) > tolerance:
        raise MotionReuseDeclined('Attachment does not coincide with the actual curved parent surface')
    return parent


def preplan_chunk(chunk, prepared, document, machine, settings, component_meshes,
                  directory, checkpoint):
    """Execute the REAL machine planner in the worker after geometry preparation.

    Full machine checks happen here, never at the later insertion boundary.
    The worker also archives the exact material it accepted for later reuse.
    """
    from .planner import Planner
    substrate = virtual_parent(chunk, settings)
    run_settings = settings.model_copy(update={
        'parallel_slicing': False, 'geometry_preflight': False,
        'interleave_siblings': False, 'fast_slicing': False,
        'record_state': False, 'record_replay': False,
        'visual_enabled': False, 'log_steps': False,
        'log_math': False, 'instruction_math': False,
        'state_solver_iterations': False, 'log_solver_iterations': False,
        'run_directory': str(Path(directory) / 'isolated_motion'),
        'output_directory': str(Path(directory) / 'isolated_motion'),
    })

    # The main run must not spend hours waiting for a background candidate.
    # Exceeding the budget declines ONLY isolated instruction speculation;
    # its complete mapped geometry remains available to normal planning.
    deadline = time.monotonic() + 180.0

    class ControlledAudit(Audit):
        def checkpoint(self):
            check_speculative_budget(checkpoint,deadline)
            super().checkpoint()

    audit = ControlledAudit(run_settings, Path(directory) / 'isolated_motion')
    try:
        planner = Planner(document, machine, run_settings, audit,
                          component_meshes=component_meshes)
        planner._virtual_substrate = substrate
        planner._prepared_override = {chunk.id: str(prepared)}
        planner._parallel_contours = []
        planner._parallel_bead_records = []
        planner.plan.preview = True   # Never export the idealized-parent job.
        result = planner.run(chunks=[chunk])
        if not result.complete or not any(i.kind == 'extrude' for i in result.instructions):
            raise MotionReuseDeclined('Independent chunk did not produce a complete deposition plan')
        if len(result.instructions) != len(planner._parallel_contours):
            raise MotionReuseDeclined('Instruction/contour provenance count mismatch')
        if len(result.instructions) > MAX_COMMANDS:
            raise MotionReuseDeclined('Isolated chunk exceeds bounded instruction archive size')
        manifest = {
            'schema': SCHEMA, 'chunk': chunk.id, 'parent': chunk.parent,
            'fingerprint': chunk_fingerprint(chunk),
            'document_digest': document.digest,
            'machine_sha256': sha256(machine.model_dump_json().encode()).hexdigest(),
            'settings_sha256': sha256(settings.model_dump_json(exclude={'performance_profiling'}).encode()).hexdigest(),
            'prepared_sha256': sha256(Path(prepared).read_bytes()).hexdigest(),
            'home': planner.kinematics.home.tolist(),
            'original_attachment_frame': chunk.to_part.tolist(),
            'substrate': 'actual_curved_parent_surface_in_child_attachment_frame',
            'isolation_assumption': 'parent_complete; no future sibling material',
            'instructions': len(result.instructions),
            'material_schema': MATERIAL_SCHEMA,
        }
        material = capture_material(planner, result.instructions)
        material_buffer = io.BytesIO()
        np.savez(material_buffer, **material)
        material_bytes = material_buffer.getvalue()
        manifest['material_sha256'] = sha256(material_bytes).hexdigest()
        destination = Path(directory) / (chunk.id+'.snmotion')
        pending = destination.with_suffix('.snmotion.pending')
        with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as output:
            output.writestr('manifest.json', json.dumps(manifest, separators=(',', ':')))
            output.writestr('instructions.json', json.dumps({
                'commands': [asdict(i) for i in result.instructions],
                'contours': planner._parallel_contours,
            }, separators=(',', ':')))
            output.writestr('material.npz', material_bytes)
        pending.replace(destination)
        return destination
    finally:
        audit.close()


def read_motion(path, chunk, document, machine, settings, prepared):
    try:
        with zipfile.ZipFile(path) as archive:
            if set(archive.namelist()) not in ({'manifest.json', 'instructions.json'},
                                                {'manifest.json', 'instructions.json', 'material.npz'}):
                raise MotionReuseDeclined('Unexpected isolated instruction archive members')
            manifest = json.loads(archive.read('manifest.json'))
            content = json.loads(archive.read('instructions.json'))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise MotionReuseDeclined('Cannot read isolated instruction archive') from exc
    expected = {
        'schema': SCHEMA, 'chunk': chunk.id, 'parent': chunk.parent,
        'fingerprint': chunk_fingerprint(chunk),
        'document_digest': document.digest,
        'machine_sha256': sha256(machine.model_dump_json().encode()).hexdigest(),
        'settings_sha256': sha256(settings.model_dump_json(exclude={'performance_profiling'}).encode()).hexdigest(),
        'prepared_sha256': sha256(Path(prepared).read_bytes()).hexdigest(),
    }
    # Older and externally constructed archives may hash the entire Settings
    # object. The diagnostic toggle cannot change physical instructions.
    compatible_settings = {expected['settings_sha256']}
    for enabled in (True, False):
        legacy = settings.model_copy(update={'performance_profiling': enabled})
        compatible_settings.add(sha256(legacy.model_dump_json().encode()).hexdigest())
    if (manifest.get('settings_sha256') not in compatible_settings or
            any(manifest.get(k) != v for k, v in expected.items() if k != 'settings_sha256')):
        raise MotionReuseDeclined('Stale model, machine, setting, or prepared-geometry certificate')
    commands, contours = content.get('commands'), content.get('contours')
    if (not isinstance(commands, list) or not 1 <= len(commands) <= MAX_COMMANDS
            or len(commands) != manifest.get('instructions')
            or not isinstance(contours, list) or len(contours) != len(commands)):
        raise MotionReuseDeclined('Invalid isolated instruction count or source provenance')
    from .planner import Instruction
    try:
        instructions = [Instruction(**record) for record in commands]
    except (ValueError, TypeError) as exc:
        raise MotionReuseDeclined('Invalid isolated instruction structure') from exc
    return instructions, contours



def capture_material(planner, commands):
    """Capture the isolated worker's accepted geometry, not the assumed parent.

    CollisionWorld.assume_solid preloads a conservative parent envelope;
    _parallel_material_prefix points *after* that envelope. Support.beads,
    unlike collision centers, contain only the printed child in this run.
    """
    prefix = getattr(planner, '_parallel_material_prefix', None)
    if prefix is None or not 0 <= prefix <= len(planner.world.centers):
        raise MotionReuseDeclined('Isolated parent/material boundary was not recorded')
    beads = planner.support.beads
    centers = np.asarray(planner.world.centers[prefix:], dtype='<f8').reshape(-1, 3)
    radii = np.asarray(planner.world.radii[prefix:], dtype='<f8').reshape(-1)
    bead_records = np.asarray(planner._parallel_bead_records, dtype='<f8').reshape(-1, 3)
    if (not len(centers) or not len(beads) or len(centers) > MAX_SPHERES
            or len(beads) > MAX_BEADS or len(bead_records) > len(commands)
            or len(centers) != len(radii)):
        raise MotionReuseDeclined('Isolated material geometry has invalid dimensions')
    if len(bead_records) and (np.any(bead_records[:, 0] < 0)
            or np.any(bead_records[:, 0] >= len(commands))
            or any(commands[int(index)].kind != 'extrude' for index in bead_records[:, 0])):
        raise MotionReuseDeclined('Isolated bead-to-instruction provenance invalid')
    result = dict(sphere_centers=centers, sphere_radii=radii,
                  bead_centers=np.asarray([b[0] for b in beads], dtype='<f8'),
                  bead_axes=np.asarray([b[1] for b in beads], dtype='<f8'),
                  bead_halves=np.asarray([b[2] for b in beads], dtype='<f8'),
                  bead_records=bead_records)
    if any(not np.isfinite(v).all() for v in result.values()):
        raise MotionReuseDeclined('Isolated accepted material contains nonfinite geometry')
    return result


def read_material(path):
    """Load and authenticate worker-computed material; no printer geometry search."""
    try:
        with zipfile.ZipFile(path) as archive:
            if 'material.npz' not in archive.namelist():
                raise MotionReuseDeclined('Legacy archive lacks precomputed deposition geometry')
            manifest = json.loads(archive.read('manifest.json'))
            member = archive.getinfo('material.npz')
            if member.file_size > 512 * 1024 * 1024:
                raise MotionReuseDeclined('Isolated material archive exceeds memory budget')
            blob = archive.read('material.npz')
        if (manifest.get('material_schema') != MATERIAL_SCHEMA or
                sha256(blob).hexdigest() != manifest.get('material_sha256')):
            raise MotionReuseDeclined('Isolated material checksum or schema mismatch')
        keys = {'sphere_centers', 'sphere_radii', 'bead_centers',
                'bead_axes', 'bead_halves', 'bead_records'}
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            if set(data.files) != keys:
                raise MotionReuseDeclined('Isolated material archive fields mismatch')
            values = {k: np.array(data[k], dtype=float, copy=True) for k in keys}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise MotionReuseDeclined('Cannot load isolated deposited material') from exc
    n = len(values['sphere_centers'])
    b = len(values['bead_centers'])
    if not (0 < n <= MAX_SPHERES and 0 < b <= MAX_BEADS
            and values['sphere_centers'].shape == (n, 3)
            and values['sphere_radii'].shape == (n,)
            and values['bead_axes'].shape == (b, 3, 3)
            and values['bead_halves'].shape == (b, 3)
            and values['bead_records'].ndim == 2
            and values['bead_records'].shape[1] == 3
            and all(np.isfinite(v).all() for v in values.values())
            and np.all(values['sphere_radii'] > 0)
            and np.all(values['bead_halves'] > 0)):
        raise MotionReuseDeclined('Precomputed material dimensions/values invalid')
    return values


def attachment_surface_matches(planner, chunk):
    """The *only* insertion-side material check: every interface anchor on print.

    Anchors are the mesh's saved contact vertices in the original part frame.
    We use the live deposited-bead support index (not the ideal parent mesh),
    and the same contact math as the rest of Sn Slicer. Finite anchors give a
    discretized physical contact certificate, not continuous surface identity.
    """
    points = transform_points(np.asarray(chunk.to_part, dtype=float),
                              np.asarray(chunk.support_points, dtype=float))
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 3:
        raise MotionReuseDeclined('No attachment anchors in the saved chunk')
    if not np.isfinite(points).all():
        raise MotionReuseDeclined('Invalid attachment coordinates')
    spans = getattr(planner, '_chunk_material_spans', {})
    intervals = spans.get(chunk.parent)
    # Accept legacy single intervals and the complete sequence of intervals
    # accumulated when the parent's toolpaths were interleaved with siblings.
    if intervals is not None and len(intervals) == 2 and all(
            isinstance(item, (int, np.integer)) for item in intervals):
        intervals = (tuple(intervals),)
    if (not intervals or any(not (0 <= start < end <= len(planner.support.beads))
                             for start, end in intervals)):
        raise MotionReuseDeclined('Physical parent deposition range is not finished or available')
    # Frozen view shares the *same* indexed physical beads, but exposes only
    # the completed parent interval. Later/earlier siblings cannot masquerade
    # as the declared attachment surface, even if they touch an anchor point.
    parent_support = planner.support.frozen()
    parent_support._bead_ranges = tuple(intervals)
    parent_support.bed = None
    parent_support.substrates = []
    normal = np.array(np.asarray(chunk.to_part, dtype=float)[:3, 2], copy=True)
    length = np.linalg.norm(normal)
    if not np.isfinite(length) or length < 1e-10:
        raise MotionReuseDeclined('Invalid pseudo-bed attachment normal')
    normal /= length
    normals = np.broadcast_to(normal, points.shape)
    # Do not use the worker's virtual solid or its conservative collision
    # spheres as proof of deposited parent coverage. All original anchors
    # must contact live printed bead geometry at the scheduled interface.
    covered = parent_support.contacts(points, normals,
                                      planner.settings.layer_height, anchors=True)
    if not np.all(covered):
        raise MotionReuseDeclined(f'Printed parent misses {int(np.count_nonzero(~covered))} of '
                                  f'{len(points)} saved pseudo-bed anchor points')
    return int(len(points))


def fast_approach(planner, destination, point, normal):
    """Three-leg parked-bed arrival, before invoking exhaustive route search.

    These are *new* physical transition instructions, not verification of the
    worker's already-solved deposition program. Every proposed transition
    must still clear the actual machine/collision world.
    """
    q0 = np.asarray(planner.q, dtype=float)
    q1 = np.asarray(destination, dtype=float)
    if len(q0) < 3 or len(q1) != len(q0):
        return None
    # Only a certified Cartesian translation axis may be parked by directly
    # setting its coordinate. Generic mixed joint chains use normal routing.
    if 2 not in planner.kinematics.generic_ik.affine_translation_axes:
        return None
    ceiling = float(planner.kinematics.maximum[2])
    floor = float(planner.kinematics.minimum[2])
    if not np.isfinite(ceiling) or ceiling <= floor:
        return None
    safe = min(ceiling, max(q0[2], q1[2], planner.kinematics.home[2]))
    if safe <= max(q0[2], q1[2]) + 2 * planner.settings.layer_height:
        return None
    up0 = q0.copy(); up0[2] = safe
    up1 = q1.copy(); up1[2] = safe
    candidates = [[up0, up1, q1]]
    # Work-conserving: try three checked segments, never an exhaustive IK
    # search within this fast path. General routing remains the fallback.
    contact = np.asarray([planner.current_point, point], dtype=float)
    for route in candidates:
        previous = q0
        try:
            clear = all(planner.world.sweep(a, b, contact, travel=True).clear
                        for a, b in zip([previous, *route[:-1]], route))
        except PlanningError as exc:
            if exc.code in ('CANCELLED', 'LOG_STORAGE', 'DISPLAY_STORAGE'):
                raise
            clear = False
        if clear:
            return route
    return None


def commit_precomputed_motion(planner, chunk, commands, first, route, material, anchors):
    """Append instructions and worker material before one display/replay event."""
    from .instruction_blocks import recipe
    planner.audit.checkpoint()
    planner._context['chunk'] = chunk.id
    planner._retract()
    for q in route:
        pose = planner.kinematics.forward(q)
        point = transform_points(np.linalg.inv(pose.frames[planner.machine.bed]), pose.tip)
        rotating = np.any(abs(q-planner.q)[planner.kinematics.rotary] > 1e-3)
        planner._append(q, point, commands[first].normal,
                        'transform' if rotating else 'travel', 'transition',
                        seconds=float(np.linalg.norm(point-planner.current_point))/planner.settings.travel_speed)
    planner._retract(undo=True)
    start = len(planner.plan.instructions)
    suffix = commands[first:]
    # The archive already contains the exact geometry accepted by the worker.
    # No _motion_trace, IK, per-command sweep, check_path, or check_motion here.
    planner.plan.instructions.extend(suffix)
    world = planner.world
    sphere_centers = material['sphere_centers']
    sphere_radii = material['sphere_radii']
    world.centers.extend(sphere_centers)
    world.radii.extend(sphere_radii)
    world._include_material(sphere_centers, sphere_radii)
    support = planner.support
    old_bulk = support.bulk_loading
    try:
        support.bulk_loading = True
        support.beads.extend((c, a, h) for c, a, h in zip(
            material['bead_centers'], material['bead_axes'], material['bead_halves']))
        # Rebuild the exact oriented-box index once, rather than rebuilding
        # individual traces and validating one instruction at a time.
        support.finish_bulk_load()
    finally:
        support.bulk_loading = old_bulk
    world.register_material_geometry(support)
    first_id = world._deposit_index
    planner.audit.record_material(first_id, {'kind':'isolated_chunk_occupancy',
        'centers':sphere_centers, 'radii':sphere_radii, 'chunk':chunk.id})
    world._deposit_index = first_id + 1
    last = suffix[-1]
    planner.q = np.asarray(last.joints, dtype=float)
    planner.current_point = np.asarray(last.point, dtype=float)
    planner._context.update(chunk=chunk.id, layer=last.layer, role=last.role)
    planner._retracted = next((c.kind == 'retract' for c in reversed(suffix)
                               if c.kind in ('retract','unretract')), False)
    planner._target_start_normal = np.asarray(last.normal, dtype=float)
    for offset in range(0, len(suffix), 8192):
        planner._bulk_cycles.append((start+offset,
            start+min(len(suffix), offset+8192), recipe(suffix[offset:offset+8192])))
    stats = planner.plan.stats
    stats['parallel_machine_instructions_copied'] = stats.get('parallel_machine_instructions_copied', 0) + len(suffix)
    stats['parallel_chunks_copied'] = stats.get('parallel_chunks_copied', 0) + 1
    stats['parallel_attachment_anchors_checked'] = stats.get('parallel_attachment_anchors_checked', 0) + anchors
    stats['parallel_insertion_mode'] = 'precomputed_material_and_attachment_anchors'
    planner.audit.set_state('planner', {'joints':planner.q,'point':planner.current_point,
        'context':planner._context,'retracted':planner._retracted,
        'instruction_count':len(planner.plan.instructions)})
    planner.audit.emit('instruction_cycle',
        'Pasted isolated machine instructions after printed-parent attachment match',
        data={'start_index':start,'count':len(suffix),'chunk':chunk.id,
              'attachment_anchors':anchors,'per_instruction_reverification':False,
              'precomputed_material_spheres':len(sphere_centers),
              'block':recipe(suffix)}, visual={'instruction':asdict(last)})
    records = material['bead_records']
    bead_records = [[start + int(idx) - first, float(h), float(w)]
                    for idx, h, w in records if idx >= first]
    return start, len(suffix), bead_records


def _shadow_support(original, settings):
    """Separate mutable support index: validation cannot poison a live job."""
    from .support import MaterialSupport
    result = MaterialSupport(settings, None)
    # The live bed is already a section polygon. Shapely geometry is immutable.
    result.bed = original.bed
    result.substrates = list(original.substrates)
    result.beads = list(original.beads)
    result.bulk_loading = True
    result.finish_bulk_load()
    return result


def _accepted_trace(planner, q0, q1, p0, p1, command):
    points, normals = planner._motion_trace(q1, p1, start_q=q0, start_point=p0)
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    if length <= PATH_POSITION_EPSILON or command.bead_height is None or command.bead_height <= 0:
        raise MotionReuseDeclined('Invalid precomputed bead geometry or height')
    area = np.pi*(planner.machine.filament_diameter/2)**2
    width = command.extrusion*area/(length*command.bead_height)
    if not np.isfinite(width) or width <= 0:
        raise MotionReuseDeclined('Invalid precomputed filament/width value')
    axes = planner.kinematics.generic_ik.affine_translation_axes
    affine = (all(i in axes for i in np.flatnonzero(q1 != q0))
              and np.array_equal(normals, np.broadcast_to(normals[0], normals.shape))
              and np.all(np.linalg.norm(np.diff(points, axis=0), axis=1)>PATH_POSITION_EPSILON))
    return points, normals, float(command.bead_height), float(width), affine


def verify_motion(planner, commands, contours, first, anchor_q, anchor_p):
    """Verify fixed proposed machine instructions against ACTUAL current material.

    No IK re-solving or new deposition commands: every original q and E is
    preserved. Path-level frozen support ensures a wall cannot support itself.
    This is a transactional shadow validation; return recorded bead traces.
    """
    from .instruction_shortcuts import ProofAudit
    from .layer_schedule import fork_world
    from .quality import normal_quality_limit
    from .math3d import angle
    proof = ProofAudit(planner.audit)
    world = fork_world(planner.world)
    world.material_geometry = None
    world.material_geometry_sphere_count = -1
    support = _shadow_support(planner.support, planner.settings)
    kin = planner.kinematics
    previous_q = np.asarray(anchor_q, dtype=float)
    previous_p = np.asarray(anchor_p, dtype=float)
    traces = []
    last_path = None
    prior_path_material = None
    # Incorporation arrives unretracted at the first deposition anchor.
    retracted = False
    quality_limit = normal_quality_limit(planner.settings)
    for index in range(first, len(commands)):
        planner.audit.checkpoint()
        command = commands[index]
        if command.kind not in ('extrude', 'travel', 'transform', 'retract', 'unretract'):
            raise MotionReuseDeclined('Unknown isolated machine command')
        q = np.asarray(command.joints, dtype=float)
        point = np.asarray(command.point, dtype=float)
        normal = np.asarray(command.normal, dtype=float)
        if (command.chunk != commands[first].chunk or q.shape != previous_q.shape
                or point.shape != (3,) or normal.shape != (3,)
                or not np.isfinite([*q, *point, *normal, command.seconds,
                                    command.extrusion]).all()
                or command.seconds <= 0):
            raise MotionReuseDeclined('Invalid isolated instruction coordinates or labels')
        try:
            kin.check_limits(q)
            pose = kin.forward(q)
            bed = pose.frames[planner.machine.bed]
            actual = transform_points(np.linalg.inv(bed), pose.tip)
            if np.linalg.norm(actual-point) > planner.settings.position_tolerance+1e-7:
                raise MotionReuseDeclined('Saved joint pose no longer reaches the target')
            if command.kind == 'extrude':
                if (retracted or command.extrusion <= 0 or command.bead_height is None
                        or not np.isfinite(command.bead_height) or command.bead_height <= 0):
                    raise MotionReuseDeclined('Saved extrusion has no positive amount/height')
                if angle(pose.up, bed[:3, :3]@normal) > quality_limit+1e-5:
                    raise MotionReuseDeclined('Saved normal violates configured deposition quality cap')
            elif command.kind in ('retract', 'unretract'):
                undo = command.kind == 'unretract'
                distance = planner.settings.retraction
                expected = distance if undo else -distance
                if (distance <= 0 or retracted != undo or command.extrusion != expected
                        or not np.array_equal(q, previous_q)):
                    raise MotionReuseDeclined('Saved retraction does not match the stationary filament balance')
                retracted = not undo
            elif command.extrusion != 0:
                raise MotionReuseDeclined('Non-deposition motion contains filament flow')
            if not np.array_equal(q, previous_q):
                contact = np.asarray([previous_p, point])
                result = world.sweep(previous_q, q, contact,
                                     travel=command.kind != 'extrude')
                if not result.clear:
                    raise MotionReuseDeclined('New material obstructs prevalidated machine sweep: '+result.reason)
            if command.kind == 'extrude':
                key = (command.layer, contours[index])
                if key != last_path:
                    prior_path_material = support.frozen()
                    last_path = key
                trace = _accepted_trace(planner, previous_q, q, previous_p, point, command)
                points, normals, height, width, affine = trace
                check = prior_path_material.check_path(points, normals, height,
                                                       command.role, proof)
                prior_path_material.check_motion(points, normals, height, check,
                                                 role=command.role, audit=proof,
                                                 contour=contours[index])
                # Accepted collision and parent material are updated only in
                # the shadow. Live material stays unchanged until all pass.
                valid = np.linalg.norm(np.diff(points, axis=0), axis=1)>PATH_POSITION_EPSILON
                world.deposit_many(points[:-1][valid], points[1:][valid],
                                   height=height, width=width)
                if affine:
                    support.add(points[0], points[-1], normals[0], height, width)
                else:
                    for a, b, n in zip(points[:-1][valid], points[1:][valid], normals[1:][valid]):
                        support.add(a, b, n, height, width)
                traces.append((index, *trace))
        except PlanningError as exc:
            if exc.code in ('CANCELLED', 'LOG_STORAGE', 'DISPLAY_STORAGE'):
                raise
            raise MotionReuseDeclined(f'Physical {exc.code}: {exc}') from exc
        previous_q, previous_p = q, point
    # All collision and support state was built independently of the live job.
    # Return the completely validated occupancy so commit is a constant-time
    # state publication rather than a second, per-bead deposition loop.
    return traces, world, support


def commit_motion(planner, chunk, commands, first, route, staged):
    """Write complete instruction/material state, THEN publish a single view event."""
    from .instruction_blocks import recipe
    from .math3d import transform_points
    from dataclasses import asdict
    planner.audit.checkpoint()
    planner._context['chunk'] = chunk.id
    planner._retract()
    # The transition is a checked real route into the worker's attachment
    # posture; its bed rotations are explicit joint motion, not frame magic.
    first_command = commands[first]
    for state in route:
        pose = planner.kinematics.forward(state)
        part = transform_points(np.linalg.inv(pose.frames[planner.machine.bed]), pose.tip)
        rotating = np.any(abs(state-planner.q)[planner.kinematics.rotary]>1e-3)
        planner._append(state, part, first_command.normal,
                        'transform' if rotating else 'travel', 'transition',
                        seconds=float(np.linalg.norm(part-planner.current_point))/planner.settings.travel_speed)
    planner._retract(undo=True)
    start = len(planner.plan.instructions)
    suffix = commands[first:]
    planner.plan.instructions.extend(suffix)
    # The actual material model was prepared completely in the independent
    # shadow state, AFTER collision and support verification. Publish the
    # occupancy/index as a single coherent replacement; no partial live
    # deposition and no second pass through source geometry or joint IK.
    _, verified_world, verified_support = staged
    first_material = len(planner.world.centers)
    original_material_id = planner.world._deposit_index
    source = verified_world
    target = planner.world
    for attribute in ('centers', 'radii', 'tree', '_indexed', '_points', '_radii',
                      '_index_blocks', '_block_extrema', 'index_build_points',
                      'material_bounds', 'maximum_bead_radius'):
        setattr(target, attribute, getattr(source, attribute))
    planner.support = verified_support
    target.register_material_geometry(verified_support)
    if len(target.centers) > first_material:
        planner.audit.record_material(original_material_id,
                                      {'kind': 'isolated_chunk_occupancy',
                                       'centers': np.asarray(target.centers[first_material:]),
                                       'radii': np.asarray(target.radii[first_material:]),
                                       'chunk': chunk.id})
        target._deposit_index = original_material_id + 1
    last = suffix[-1]
    planner.q = np.asarray(last.joints, dtype=float)
    planner.current_point = np.asarray(last.point, dtype=float)
    planner._context.update(chunk=chunk.id, layer=last.layer, role=last.role)
    planner._retracted = next((c.kind == 'retract' for c in reversed(suffix)
                               if c.kind in ('retract', 'unretract')), False)
    planner._target_start_normal = np.asarray(last.normal, dtype=float)
    # Persist one exact recipe so recovery/replay and slicing progress leap
    # directly to the complete, already-committed physical instruction block.
    for offset in range(0, len(suffix), 8192):
        block = recipe(suffix[offset:offset+8192])
        planner._bulk_cycles.append((start+offset,
                                     start+min(len(suffix), offset+8192), block))
    planner.plan.stats['parallel_machine_instructions_copied'] = (
        planner.plan.stats.get('parallel_machine_instructions_copied', 0)+len(suffix))
    planner.plan.stats['parallel_chunks_copied'] = planner.plan.stats.get('parallel_chunks_copied', 0)+1
    planner.audit.set_state('planner', {'joints':planner.q, 'point':planner.current_point,
                                       'context':planner._context, 'retracted':planner._retracted,
                                       'instruction_count':len(planner.plan.instructions)})
    planner.audit.emit('instruction_cycle', 'Pasted certified isolated chunk instructions after actual-material checks',
                       data={'start_index':start, 'count':len(suffix), 'chunk':chunk.id,
                             'full_frame_machine_coordinates':True,
                             'parent_surface':'curved original interface',
                             'block':recipe(suffix)},
                       visual={'instruction':asdict(last)})
    return start, len(suffix)


def incorporate(planner, chunk, archive, prepared):
    """Return (copy_count, first, last) or raise MotionReuseDeclined safely."""
    commands, contours = read_motion(archive, chunk, planner.document,
                                      planner.machine, planner.settings, prepared)
    first = next((i for i, command in enumerate(commands)
                  if command.kind == 'extrude'), None)
    if first is None:
        raise MotionReuseDeclined('No material deposition in isolated instruction plan')
    anchor_q = (np.asarray(commands[first-1].joints) if first else
                np.asarray(planner.kinematics.home))
    pose = planner.kinematics.forward(anchor_q)
    anchor_p = transform_points(np.linalg.inv(pose.frames[planner.machine.bed]), pose.tip)
    # The only insertion-side MATERIAL test compares every pseudo-bed anchor
    # to the actual predecessor's deposited bead geometry.
    anchors = attachment_surface_matches(planner, chunk)
    material = read_material(archive)
    route = fast_approach(planner, anchor_q, anchor_p,
                          np.asarray(commands[first].normal))
    if route is None:
        route = planner._travel_routes(anchor_q, anchor_p,
                                       np.asarray(commands[first].normal))
    if route is None:
        raise MotionReuseDeclined('Cannot establish a collision-free transition to the isolated pose')
    start, count, bead_records = commit_precomputed_motion(
        planner, chunk, commands, first, route, material, anchors)
    printable_paths = {(command.layer, contours[i])
                       for i, command in enumerate(commands)
                       if command.kind == 'extrude'}
    return count, start, commands[-1], bead_records, printable_paths
