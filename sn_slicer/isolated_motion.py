"""Independent attached-chunk *machine* planning and atomic checked insertion.

A child is prepared with its actual parent support mesh in its original
rigid attachment frame. The isolated solver runs the same Kinematics,
CollisionWorld, MaterialSupport and Planner as a normal job, with an assumed
complete parent. This is a *candidate instruction certificate*, not a claim
that future sibling material or a coarsely printed parent is identical to the
ideal parent. Incorporation must reconnect the current machine pose and
recheck the complete proposed command stream against actual deposition.

All mapped points are in child-local coordinates. The existing planner's
T_chunk->part map and T_bed(q) form the physical machine coordinates; no
Cartesian-only assumptions and no geometric flattening of curved beds.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import zipfile

import numpy as np
import trimesh

from .audit import Audit, PlanningError
from .math3d import PATH_POSITION_EPSILON, transform_points

SCHEMA = 1
MAX_COMMANDS = 1_000_000


class MotionReuseDeclined(Exception):
    """Fail closed: retry global planning from preserved geometry, not a bad copy."""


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

    The attached parent is idealized only inside this worker. No output is
    considered printable until the real deposition state accepts its sequence.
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

    class ControlledAudit(Audit):
        def checkpoint(self):
            checkpoint()
            super().checkpoint()

    audit = ControlledAudit(run_settings, Path(directory) / 'isolated_motion')
    try:
        planner = Planner(document, machine, run_settings, audit,
                          component_meshes=component_meshes)
        planner._virtual_substrate = substrate
        planner._prepared_override = {chunk.id: str(prepared)}
        planner._parallel_contours = []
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
            'settings_sha256': sha256(settings.model_dump_json().encode()).hexdigest(),
            'prepared_sha256': sha256(Path(prepared).read_bytes()).hexdigest(),
            'home': planner.kinematics.home.tolist(),
            'original_attachment_frame': chunk.to_part.tolist(),
            'substrate': 'actual_curved_parent_surface_in_child_attachment_frame',
            'isolation_assumption': 'parent_complete; no future sibling material',
            'instructions': len(result.instructions),
        }
        destination = Path(directory) / (chunk.id+'.snmotion')
        pending = destination.with_suffix('.snmotion.pending')
        with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as output:
            output.writestr('manifest.json', json.dumps(manifest, separators=(',', ':')))
            output.writestr('instructions.json', json.dumps({
                'commands': [asdict(i) for i in result.instructions],
                'contours': planner._parallel_contours,
            }, separators=(',', ':')))
        pending.replace(destination)
        return destination
    finally:
        audit.close()


def read_motion(path, chunk, document, machine, settings, prepared):
    try:
        with zipfile.ZipFile(path) as archive:
            if set(archive.namelist()) != {'manifest.json', 'instructions.json'}:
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
        'settings_sha256': sha256(settings.model_dump_json().encode()).hexdigest(),
        'prepared_sha256': sha256(Path(prepared).read_bytes()).hexdigest(),
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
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


def _shadow_support(original, settings):
    """Separate mutable support index: validation cannot poison a live job."""
    from .support import MaterialSupport
    result = MaterialSupport(settings, original.bed)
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
                if command.extrusion <= 0 or not np.isfinite(command.bead_height):
                    raise MotionReuseDeclined('Saved extrusion has no positive amount/height')
                if angle(pose.up, bed[:3, :3]@normal) > quality_limit+1e-5:
                    raise MotionReuseDeclined('Saved normal violates configured deposition quality cap')
            elif command.extrusion > 0:
                raise MotionReuseDeclined('Non-deposition command contains positive filament flow')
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
                       visual={'instruction_blocks':[recipe(suffix)],
                               'instruction':asdict(last)})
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
    route = planner._travel_routes(anchor_q, anchor_p,
                                   np.asarray(commands[first].normal))
    if route is None:
        raise MotionReuseDeclined('Cannot connect actual machine to isolated saddle-bed orientation')
    # Verify the entire unmodified suffix against a private copy of current
    # support and collision indices. The live job remains untouched on failure.
    staged = verify_motion(planner, commands, contours, first, anchor_q, anchor_p)
    start, count = commit_motion(planner, chunk, commands, first, route, staged)
    traces, _, _ = staged
    bead_records = [[start+i-first, height, width]
                    for i, _, _, height, width, _ in traces]
    printable_paths = {(command.layer, contours[i])
                       for i, command in enumerate(commands)
                       if command.kind == 'extrude'}
    return count, start, commands[-1], bead_records, printable_paths
