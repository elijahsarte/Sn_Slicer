"""Independent chunk geometry preparation; machine routing stays ordered.

The equivalence argument is a data-dependency proof: F(mesh, fixed attachment,
settings) reads no joints, deposited material, sibling paths, or output from a
previous chunk. Concurrent calls therefore commute. This is not a claim that
two independent machine-motion searches, or different native-library versions,
would produce the same job. Only built-in geometry preparation is admitted.
"""
from __future__ import annotations

from .performance import timed, geometry_worker_call

import contextlib
import copy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import io
import json
import multiprocessing as mp
import multiprocessing.connection
import queue
import threading
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Error

from .audit import ADVISORY_GEOMETRY_ERRORS, Cancelled, PlanningError
from .conventional import PathSegment, conventional_paths, external_paths
from .contours import classify_contour
from .field import IdentityField, MappedPath, RotationField
from .geometry import polygons, section
from .chunks import _unsupported
from .solid_boolean import intersection_volume, manifold_solid
from .math3d import transform_points


def has_curvature(mesh, settings):
    for permutation in ([0, 1, 2], [0, 2, 1], [1, 2, 0]):
        rotated = mesh.copy()
        rotated.vertices = rotated.vertices[:, permutation]
        lo, hi = rotated.bounds[:, 2]
        for z in np.linspace(lo+1e-5, hi-1e-5, 7):
            for polygon in polygons(section(rotated, z)):
                for ring in [polygon.exterior, *polygon.interiors]:
                    if classify_contour(np.asarray(ring.coords), settings.intent, settings.chord_tolerance,
                                        settings.smoothing, settings.smoothing_length).curved:
                        return True
    return False


@timed('geometry.certify_chunks')
def certify_chunks(chunks, source, settings, audit):
    """Conservative eligibility for independent preparation and isolated tests.

    Mesh predicates use explicit numerical tolerances. Fail closed whenever a
    fixed partition/attachment cannot be verified. Independence of computation
    follows from the function signature, not from a geometric probability.
    """
    by_id = {c.id: c for c in chunks}
    reasons = []
    if settings.backend != "builtin":
        reasons.append("External engine state and start scripts are not certified independent")
    if len(chunks) < 2 or not any(c.parent for c in chunks):
        reasons.append("No distinct attached chunks separated by a frame transition")
    if len(chunks) > 64:
        reasons.append("Partition exceeds bounded certification work limit (64 chunks)")
    tolerance = max(1e-5, abs(source.volume)*1e-6)
    meshes = []
    transition_ids = set()
    seen = set()
    for c in chunks:
        audit.checkpoint()
        rotation = c.to_part[:3, :3]
        if not c.mesh.is_watertight or not c.mesh.is_volume or not np.isfinite(c.mesh.vertices).all():
            reasons.append(f"{c.id}: domain is not a closed positive solid")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or np.linalg.det(rotation) < .999999:
            reasons.append(f"{c.id}: frame is not a rigid proper transform")
        if c.parent:
            if c.parent not in seen or len(c.support_points) < 3:
                reasons.append(f"{c.id}: attachment dependency is missing or cyclic")
            else:
                parent = by_id[c.parent]
                if not np.allclose(c.to_part, parent.to_part, atol=1e-7):
                    transition_ids.update((c.id, c.parent))
                contact = trimesh.transform_points(c.support_points, c.to_part)
                parent_mesh = meshes[list(by_id).index(c.parent)]
                _, distance, _ = trimesh.proximity.closest_point(parent_mesh, contact)
                if np.max(distance) > max(1e-4, settings.chord_tolerance*.2):
                    reasons.append(f"{c.id}: contact does not lie on declared parent")
        if any(name not in seen for name in c.after):
            reasons.append(f"{c.id}: order dependency is missing or cyclic")
        seen.add(c.id)
        transformed = c.mesh.copy(); transformed.apply_transform(c.to_part)
        mesh = c.part_mesh if c.part_mesh is not None else transformed
        if c.part_mesh is not None and (mesh.vertices.shape != transformed.vertices.shape or
                not np.allclose(mesh.vertices, transformed.vertices, atol=1e-8, rtol=0) or not np.array_equal(mesh.faces, transformed.faces)):
            reasons.append(f"{c.id}: fixed partition no longer matches local domain")
        meshes.append(mesh)
    volume_error = abs(sum(m.volume for m in meshes)-source.volume)
    if volume_error > tolerance:
        reasons.append("Partition does not conserve the original volume")
    max_overlap = 0.
    overlap_pairs = []
    # A missing *motion-testing* frame transition does not invalidate a
    # read-only geometry preparation proof. Still perform the normal mesh
    # disjointness checks before permitting same-frame preparation.
    nongeometric_reason = "No distinct attached chunks separated by a frame transition"
    if len(chunks) <= 64 and not any(r != nongeometric_reason for r in reasons):
        @lru_cache(maxsize=None)
        def original_solid(index):
            solid = manifold_solid(meshes[index])
            if solid.status() != Error.NoError:
                raise ValueError(f"Invalid chunk solid: {solid.status()}")
            return solid

        for i, a in enumerate(meshes):
            for j in range(i+1, len(meshes)):
                audit.checkpoint()
                b = meshes[j]
                if np.any(a.bounds[1] < b.bounds[0]-1e-6) or np.any(b.bounds[1] < a.bounds[0]-1e-6):
                    continue
                try:
                    # Simplification of a shared skin can produce an apparent
                    # nonzero volume. Measure the original solids directly.
                    overlap = intersection_volume(original_solid(i), original_solid(j))
                    max_overlap = max(max_overlap, overlap)
                    if overlap > tolerance:
                        reasons.append("Chunk interiors overlap")
                        overlap_pairs.append({'chunks': [chunks[i].id, chunks[j].id], 'volume_mm3': overlap})
                except Exception as exc:
                    reasons.append("Cannot establish disjoint interiors: "+str(exc))
    if not transition_ids:
        reasons.append("No intermediate chunk-frame transformation")
    # A frame transition is required for *isolated motion testing*, not for
    # independent geometry preparation. Every chunk's section/path mapping is
    # a pure function of its own immutable mesh, attachment and settings.
    # Keep the original conservative motion-test certification unchanged.
    isolated_test_only = {
        "No distinct attached chunks separated by a frame transition",
        "No intermediate chunk-frame transformation",
    }
    preparation_reasons = [reason for reason in reasons
                           if reason not in isolated_test_only]
    can_prepare_independently = len(chunks) >= 2 and not preparation_reasons
    records = []
    for c in chunks:
        ancestors=set();pending=[c.parent,*c.after]
        while pending:
            name=pending.pop()
            if name in by_id and name not in ancestors and name!=c.id:
                ancestors.add(name);pending.extend([by_id[name].parent,*by_id[name].after])
        records.append({"id": c.id, "parent": c.parent, "order_after":list(c.after),
                        "prerequisites": [node.id for node in chunks if node.id in ancestors],
                        "eligible": not reasons and c.id in transition_ids,
                        "preparation_eligible": can_prepare_independently,
                        "preparation_reasons": preparation_reasons,
                        "reasons": reasons or ([] if c.id in transition_ids else ["No frame transition for this chunk"])})
    report = {"scope": "chunk fields, sections, perimeters, infill and inverse mapping only",
              "proof": "Each call reads only immutable chunk geometry, fixed substrate and settings; results consumed in original order. IK, collision occupancy and travel remain sequential.",
              "volume_error": volume_error, "overlap_volume": max_overlap, "overlap_pairs": overlap_pairs,
              "predicate_tolerance_mm3": tolerance,
              "chunks": records}
    audit.emit("independence", "Independent chunk preparation eligibility checked", data=report)
    audit.set_state("independence", report)
    return report


def classify_chunk(chunk, settings):
    curved = has_curvature(chunk.mesh, settings)
    curved_support = len(chunk.support_points) > 0 and np.ptp(chunk.support_points[:, 2]) > settings.chord_tolerance
    if curved_support and not settings.field_enabled:
        raise PlanningError("CURVED_SUBSTRATE_REQUIRES_FIELD", "A curved attachment requires field mapping", chunk=chunk.id)
    # Tangent-following rotary motion already handles a supported curved XY
    # outline. Deforming such a domain adds no fidelity and can ill-condition
    # a tetrahedralization containing tiny, preserved boolean slivers.
    needs_reorientation = _unsupported(chunk.mesh, settings, initial_bed=chunk.parent is None)
    use_field = settings.field_enabled and (curved_support or (curved and needs_reorientation and settings.intent != "faceted"))
    return {"curvature_evidence": curved, "field": use_field,
            "unsupported_sections": needs_reorientation, "curved_support": curved_support,
            "parent": chunk.parent, "frame": chunk.to_part}


class _LayerControl:
    next_layer = 0
    previous = None
    contour_offset = 0


def _can_skip_section_layers(chunk, settings):
    return (chunk.classification is not None and not chunk.classification['field']
            and settings.backend == 'builtin' and settings.instruction_shortcut_version >= 3)


class ChunkPathStream:
    def __init__(self, chunk, settings, audit):
        self.control = _LayerControl()
        self.iterator = _chunk_paths(chunk, settings, audit, self.control)
        self.can_skip = _can_skip_section_layers(chunk, settings)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iterator)

    def skip_layers(self, last_layer, path_count, previous):
        if not self.can_skip:
            raise ValueError('This path stream cannot skip a certified section interval')
        self.control.next_layer = last_layer+1
        self.control.previous = np.asarray(previous)
        self.control.contour_offset += path_count-1


@timed('geometry.chunk_paths')
def chunk_paths(chunk, settings, audit):
    return ChunkPathStream(chunk, settings, audit)


# Native process crashes remain terminal inside one chart search, but a
# different checked attachment partition is a new boundary that may avoid the
# crash. Keep the shared advisory set plus the isolated-worker crash code for
# layout fallback only.
PARTITION_GEOMETRY_ERRORS = ADVISORY_GEOMETRY_ERRORS | {'FIELD_MESHER_PROCESS'}

MAX_NESTED_ATTACHMENT_LAYOUTS = 2
# Preformed-shell fallback pieces get one nested piece layout level, not the
# full direct-chunk nesting depth, so a failing shell piece cannot repeatedly
# repartition its own pieces across the bounded layout allowance.
MAX_PREFORMED_SHELL_PIECE_LAYOUT_LEVELS = 1


def _chunk_paths(chunk, settings, audit, control, *, allow_partition=True, preformed_shell=False,
                 allow_rejoining=False, partition_level=0):
    classification = chunk.classification or classify_chunk(chunk, settings)
    use_field = classification["field"]
    if use_field:
        partition_geometry = (allow_partition and chunk.substrate is not None and settings.chunking
                              and settings.backend == 'builtin' and settings.instruction_shortcut_version >= 6
                              and not chunk.internal_bottom and not chunk.internal_top)
        # Direct layouts must keep a hollow chunk's skin context. The shell
        # fallback below replaces it with a preformed shell, so it may run.
        can_partition = partition_geometry and (chunk.skin_context is None or not settings.hollow)
        staged_decline = None
        # A closed radial attachment has no preferred Cartesian side. Test
        # its periodic chart before partitioning it into directional pieces.
        if can_partition:
            from .annular_chart import prepare_annular, AnnularDeclined
            from shapely.errors import GEOSException
            from .audit import advisory_geometry, ADVISORY_GEOMETRY_ERRORS
            try:
                with advisory_geometry():
                    annular=prepare_annular(chunk,settings,audit,lambda rest:_chunk_paths(rest,settings,audit,_LayerControl(),allow_partition=False))
            except (AnnularDeclined, ValueError, GEOSException) as error:
                audit.emit('annular_chart_declined','Radial layout did not pass geometric preparation',data={'chunk':chunk.id,'reason':str(error)})
            except PlanningError as error:
                if error.code not in PARTITION_GEOMETRY_ERRORS and not error.code.startswith('GAP_'):raise
                audit.emit('annular_chart_declined','Complementary radial sector could not be prepared',data={'chunk':chunk.id,'reason':error.code})
            else:
                if annular is not None:
                    yield from annular
                    return
        if (can_partition or allow_rejoining) and not settings.hollow:
            staged, staged_decline = _prepare_primary_attachment_layout(
                chunk, settings, audit, allow_partition, shared_continuation=allow_rejoining and not can_partition)
            if staged:
                yield from _partition_paths(chunk, audit, *staged)
                return
        from .field_charts import prepare_field_chart
        try:
            deformation=prepare_field_chart(chunk,settings,audit)
        except PlanningError as error:
            deformation = None
            if (error.code in ('FIELD_MESHER_PROCESS', 'FIELD_DOMAIN_RECOVERY', 'FIELD_DOMAIN_CONDITIONING')
                    and settings.allow_planar_fallback
                    and settings.instruction_shortcut_version >= 6
                    and chunk.substrate is not None and len(chunk.support_points) >= 3):
                from .field_charts import attachment_frames, chart_frames, planar_chart
                proposals = chart_frames(chunk)
                planar = planar_chart(chunk, settings, audit, proposals)
                if planar is None:
                    extra = attachment_frames(chunk, settings, audit, proposals)
                    if extra:
                        planar = planar_chart(chunk, settings, audit, extra, start_number=len(proposals))
                if planar is not None:
                    message = ('Selected a checked undeformed planar chart after a native mesher exit'
                               if error.code == 'FIELD_MESHER_PROCESS' else
                               'Selected a checked undeformed planar chart after native domain preparation failed')
                    audit.emit('field_planar_after_mesher_crash',
                               message,
                               level='WARNING', data={'chunk': chunk.id, 'cause_code': error.code,
                                                      'exit_code': error.details.get('exit_code')})
                    deformation = planar
            if deformation is None:
                if not partition_geometry or error.code not in PARTITION_GEOMETRY_ERRORS:
                    if staged_decline is not None:
                        error.details['earlier_layout_decline'] = staged_decline
                    raise
                if error.code == 'FIELD_SEARCH_TIME_LIMIT':
                    # Only the initial chart scope expired. Respect cancellation
                    # and any enclosing deadline before independent layout work.
                    audit.checkpoint()
                    audit.emit('field_partition_after_timeout',
                               'Initial chart search expired. Checking alternative attachment layouts',
                               level='WARNING', data={'chunk':chunk.id, **error.details})
                if settings.hollow:
                    if not preformed_shell:
                        from .hollow import sampled_shell_is_solid
                        try:
                            contains_no_cavity = sampled_shell_is_solid(chunk.mesh, settings, audit)
                        except PlanningError as shell_error:
                            if isinstance(shell_error, Cancelled):
                                raise
                            error.details['partition_shell'] = {'code': shell_error.code, 'message': str(shell_error)}
                            raise error from shell_error
                        if not contains_no_cavity:
                            from .hollow_solid import prepare_hollow_solid
                            try:
                                shell = timed('geometry.partition_shell')(prepare_hollow_solid)
                                chunk = replace(chunk, mesh=shell(chunk.mesh, settings, audit))
                            except PlanningError as shell_error:
                                if isinstance(shell_error, Cancelled):
                                    raise
                                error.details['partition_shell'] = {'code': shell_error.code, 'message': str(shell_error),
                                                                    'details': shell_error.details}
                                raise error from shell_error
                        else:
                            audit.emit('field_partition_shell', 'The unsplit reference shell fills its source volume at every sampled layer',
                                       data={'chunk':chunk.id, 'wall_thickness_mm':settings.hollow_wall_thickness,
                                             'cap_thickness_mm':settings.hollow_cap_thickness})
                    previous_level = getattr(audit, '_partition_level', None)
                    audit._partition_level = partition_level
                    try:
                        yield from _partitioned_chunk_paths(chunk, settings, audit, error, preformed_shell=True)
                    finally:
                        if previous_level is None:
                            if hasattr(audit, '_partition_level'):
                                del audit._partition_level
                        else:
                            audit._partition_level = previous_level
                else:
                    previous_level = getattr(audit, '_partition_level', None)
                    audit._partition_level = partition_level
                    try:
                        if staged_decline is None:
                            yield from _partitioned_chunk_paths(chunk, settings, audit, error)
                        else:
                            yield from _partitioned_chunk_paths(chunk, settings, audit, error,
                                                                 staged_decline=staged_decline)
                    finally:
                        if previous_level is None:
                            if hasattr(audit, '_partition_level'):
                                del audit._partition_level
                        else:
                            audit._partition_level = previous_level
                return
    else:deformation=IdentityField(chunk.mesh)
    audit.emit("strategy", f"{chunk.id}: {'rotation-field domain' if deformation.active else 'conventional domain'}",
               data={**classification,'actual_field':bool(deformation.active),
                     'rigid_planar_recovery':bool(use_field and not deformation.active)})
    if settings.hollow and settings.backend != 'builtin':
        raise PlanningError('HOLLOW_BACKEND_UNSUPPORTED',
                            'Hollow requires the built-in geometry engine; select Built-in under Slicing settings')
    generator = conventional_paths if settings.backend == "builtin" else external_paths
    paths=(conventional_paths(deformation.mesh,settings,audit,centered_sections=True,
                              homogeneous=chunk.homogeneity if settings.instruction_shortcut_version >= 2 else (),
                              control=control,internal_bottom=chunk.internal_bottom,
                              internal_top=chunk.internal_top,layer_offset=chunk.layer_offset,
                              skin_context=chunk.skin_context, preformed_shell=preformed_shell)
           if settings.backend=='builtin' and isinstance(deformation,IdentityField) else
           conventional_paths(deformation.mesh,settings,audit,adaptive_gaps=True,
                              internal_bottom=chunk.internal_bottom,
                              internal_top=chunk.internal_top, preformed_shell=preformed_shell)
           if settings.backend=='builtin' else generator(deformation.mesh,settings,audit))
    for index, path in enumerate(paths):
        with audit.scope(chunk=chunk.id, layer=path.layer, contour=index+control.contour_offset, evaluation="prepare_path"):
            mapped = deformation.map_path(path.points, settings, audit, thickness=path.thickness)
        # Never suspend a context-variable scope across a generator yield: a
        # cancelled worker can later finalize its iterator on another thread.
        yield path, mapped


def _layout_decline(error, layout, audit):
    report = {'piece': error.details.get('attachment_piece'), 'code': error.code, 'message': str(error),
              'layout': layout, 'chart_attempts': error.details.get('rigid_chart_attempts')}
    # A continuation may have exhausted its own layouts before the direct
    # chart failed. Keep those child outcomes alongside the parent chart.
    for key in ('earlier_layout_decline', 'exit_code', 'native_diagnostic', 'input_mesh', 'meshing_attempts',
                'mesh_variants', 'seconds', 'elapsed_s', 'limit_s', 'active_frame'):
        if key in error.details:
            report[key] = error.details[key]
    audit.emit('field_partition_layout_rejected', 'An attachment layout failed geometry preparation',
               level='WARNING', data=report)
    return report


def _prepare_primary_attachment_layout(chunk, settings, audit, allow_nested_rejoining, *, shared_continuation=False):
    from itertools import chain
    from .attachment_partition import attached_core_layout, attachment_layouts, rejoining_attachment_layout
    from .audit import ADVISORY_GEOMETRY_ERRORS, advisory_geometry

    complementary = attachment_layouts(chunk, settings, audit, include_rejoining=False)
    if chunk.skin_context is not None:
        layouts = (('transverse', next(complementary, [])),)
    else:
        tolerance = min(1e-6, settings.chord_tolerance*1e-3)
        layouts = ((kind, rejoining_attachment_layout(chunk, settings, tolerance, audit, refine_height=higher))
                   for kind, higher in (('higher_rejoining', True), ('rejoining', False)))
        if shared_continuation:
            core = attached_core_layout(chunk, settings, audit)
            layouts = chain((('continuation_core', core),), layouts,
                            zip(('continuation_complementary',), complementary))
    declines = []
    for kind, pieces in layouts:
        if not pieces:
            continue
        layout = {'continuation_core': 3, 'continuation_complementary': 2}.get(kind, 1)
        options = {'allow_nested_rejoining': allow_nested_rejoining}
        if kind == 'higher_rejoining':
            options['prepare_continuations_first'] = True
        audit.emit('field_partition_layout_begin', 'Checking a certified attachment layout',
                   data={'chunk': chunk.id, 'layout': layout, 'kind': kind, 'pieces': len(pieces)})
        try:
            with advisory_geometry():
                return (_prepare_chart_pieces(chunk, settings, audit, pieces, layout, False, **options), layout), None
        except PlanningError as error:
            if error.code not in PARTITION_GEOMETRY_ERRORS:
                raise
            declines.append({**_layout_decline(error, layout, audit), 'layout_kind': kind})
    return None, {**declines[-1], 'primary_layout_trials': declines} if declines else None


def _validate_partition_support(chunk, settings, audit, archives, layout, pieces=None):
    """Reject a fallback layout whose prepared paths lack nominal support.

    The physical planner checks these same object-space beads and writes fail
    on a nominal miss or spend the bounded segment allowance on a posture
    search.  Attachment-piece boundaries can expose sub-bead parent tapers or
    corner gaps that solid substrate witnesses accept; replay the exact
    prepared stream in publication order before committing the layout.  Each
    completed earlier piece is also a certified solid substrate for later
    pieces, matching the substrate the piece planner used when its paths were
    generated; otherwise a rotated continuation's first layer can be rejected
    even though its parent cut surface is present.
    """
    from .support import MaterialSupport
    support = MaterialSupport(settings, None)
    if chunk.substrate is not None:
        support.substrates = [chunk.substrate]
    count = 0
    offset = chunk.layer_offset
    for archive_index, (target, to_chunk) in enumerate(archives):
        first = None
        last = offset
        for path, mapped in read_paths(target):
            audit.checkpoint()
            if first is None:
                first = path.layer
            layer = offset+path.layer-first
            last = max(last, layer)
            path = replace(path, layer=layer, front=None)
            mapped = replace(mapped, points=transform_points(to_chunk, mapped.points),
                             normals=mapped.normals@to_chunk[:3,:3].T)
            count += 1
            points = np.asarray(mapped.points)
            normals = np.asarray(mapped.normals)
            if path.thickness is None:
                thickness = np.full(len(points), settings.layer_height)
            else:
                thickness = (path.thickness * mapped.thickness_scales
                             if mapped.thickness_scales is not None else np.full(len(points), path.thickness))
            if path.thickness is not None:
                try:
                    support.check_path(points, normals, thickness, path.role, audit,
                                       {'chunk': chunk.id, 'layer': path.layer, 'contour': count,
                                        'partition_support_preflight': True})
                except PlanningError as exc:
                    if exc.code != 'UNSUPPORTED_DEPOSITION':
                        raise
                    raise PlanningError(
                        'FIELD_PARTITION_SUPPORT',
                        'Prepared attachment-partition paths lack nominal material support: ' + str(exc),
                        phase='geometry_preparation', machine_printability='undetermined',
                        layout=layout, layer=path.layer, contour=count,
                        unsupported_samples=exc.details.get('unsupported_samples'),
                        first_unsupported_sample=exc.details.get('first_unsupported_sample')) from exc
            heights = np.broadcast_to(thickness, len(points))
            source = np.asarray(mapped.source_points) if mapped.source_points is not None else points
            for point_index in range(len(points) - 1):
                mapped_length = float(np.linalg.norm(points[point_index + 1] - points[point_index]))
                if mapped_length < 1e-8:
                    continue
                width = settings.line_width
                if path.widths is not None:
                    width_index = min(len(path.widths) - 1,
                                      int(point_index * len(path.widths) / max(1, len(points) - 1)))
                    width = float(path.widths[width_index])
                source_length = (float(np.linalg.norm(source[point_index + 1] - source[point_index]))
                                 if len(source) == len(points) else mapped_length)
                height = max(float(heights[point_index + 1]), 1e-12)
                bead_thickness = settings.layer_height if path.thickness is None else path.thickness
                width = width * (source_length / mapped_length) * (bead_thickness / height)
                support.add(points[point_index], points[point_index+1], normals[point_index+1], height, width)
        offset = last+1
        if pieces is not None:
            piece = pieces[archive_index][0]
            completed = trimesh.Trimesh(transform_points(to_chunk, piece.mesh.vertices),
                                        piece.mesh.faces, process=False)
            support.substrates.append(completed)


def _partitioned_chunk_paths(chunk, settings, audit, original_error, *, preformed_shell=False,
                             staged_decline=None):
    partition_level = getattr(audit, '_partition_level', MAX_NESTED_ATTACHMENT_LAYOUTS)
    from .attachment_partition import attachment_layouts
    from .audit import ADVISORY_GEOMETRY_ERRORS, advisory_geometry

    trials = [] if staged_decline is None else [staged_decline]
    if trials:
        original_error.details.update(partition_failure=trials[-1], partition_trials=trials)
        layouts = attachment_layouts(chunk, settings, audit, include_rejoining=False)
        if staged_decline['layout_kind'] == 'transverse':
            next(layouts, None)
    else:
        layouts = attachment_layouts(chunk, settings, audit)
    from .field_layouts import bounded_attachment_trials
    for layout, pieces in bounded_attachment_trials(layouts, start=1+len(trials)):
        try:
            with advisory_geometry():
                archives = _prepare_chart_pieces(chunk, settings, audit, pieces, layout, preformed_shell,
                                                 partition_level=partition_level)
                _validate_partition_support(chunk, settings, audit, archives, layout, pieces=pieces)
        except Cancelled:
            raise
        except PlanningError as error:
            report = _layout_decline(error, layout, audit)
            trials.append(report)
            original_error.details['partition_failure'] = report
            original_error.details['partition_trials'] = trials
            if error.code not in PARTITION_GEOMETRY_ERRORS and error.code != 'FIELD_PARTITION_SUPPORT':
                raise original_error from error
        else:
            break
    else:
        if not trials:
            original_error.details['partition'] = {'code':'NO_PARENT_ROOTED_PARTITION'}
        raise original_error

    yield from _partition_paths(chunk, audit, archives, layout)


def _partition_paths(chunk, audit, archives, layout, *, announce=True):
    # The geometry cache is incremental. Publication to the physical planner
    # remains atomic across the entire partition.
    if announce:
        audit.emit("field_partition_selected", "All attachment-piece paths passed geometry preparation",
                   data={"chunk": chunk.id, "pieces":len(archives), "layout":layout,"phase":"geometry_preparation"})
    offset = chunk.layer_offset
    for target, to_chunk in archives:
        first = None
        last = offset
        for path, mapped in read_paths(target):
            audit.checkpoint()
            if first is None:
                first = path.layer
            layer = offset+path.layer-first
            last = max(last, layer)
            yield (replace(path, layer=layer, front=None),
                   replace(mapped, points=transform_points(to_chunk, mapped.points),
                           normals=mapped.normals@to_chunk[:3,:3].T))
        offset = last+1


def _prepare_chart_pieces(chunk, settings, audit, pieces, layout, preformed_shell, *,
                          allow_nested_rejoining=False, prepare_continuations_first=False,
                          partition_level=MAX_NESTED_ATTACHMENT_LAYOUTS):
    from .prepared_cache import PreparedCache
    directory = audit.directory/"prepared"
    directory.mkdir(exist_ok=True)
    digest = sha256(chunk.id.encode("utf-8")).hexdigest()[:16]
    suffix = "-shell" if preformed_shell else ""
    if allow_nested_rejoining:
        suffix += "-staged"
    if prepare_continuations_first:
        suffix += "-higher"
    if layout > 1:
        suffix += f"-layout-{layout:02d}"
    cache = PreparedCache(settings, audit.directory, getattr(audit, "prepared_resume_source", None),
                          index_name=f"attachment-{digest}{suffix}.json")
    archives = [None]*len(pieces)
    order = enumerate(pieces)
    if prepare_continuations_first:
        # Geometry uses the certified parent mesh. A dependent cap can be
        # tested before writing the roots' paths, while physical publication
        # still waits for, and follows, every predecessor of that cap.
        order = sorted(order, key=lambda item: not item[1][0].after)
    for number, (piece, to_chunk) in order:
        audit.checkpoint()
        if piece.classification is None:
            piece.classification = classify_chunk(piece, settings)
        target = directory/f"attachment-{digest}{suffix}-{number:02d}.snpaths"
        if cache.reuse(piece, target):
            audit.emit("field_partition_piece_recovered", "Recovered verified attachment-piece geometry",
                       data={"chunk":chunk.id, "piece":piece.id, "layout":layout})
        else:
            audit.emit('field_partition_piece_begin', 'Preparing an attachment-piece chart',
                       data={'chunk':chunk.id, 'piece':piece.id, 'faces':len(piece.mesh.faces), 'layout':layout})
            pending = target.with_suffix(".pending")
            try:
                shell_option = {"preformed_shell": True} if preformed_shell else {}
                if allow_nested_rejoining and piece.after and piece.depth < settings.max_chunk_depth:
                    # Only a verified shared continuation can make one
                    # additional cut. Recursive general layouts stay disabled.
                    shell_option['allow_rejoining'] = True
                partition_limit = (MAX_PREFORMED_SHELL_PIECE_LAYOUT_LEVELS if preformed_shell
                                   else MAX_NESTED_ATTACHMENT_LAYOUTS)
                if partition_level < partition_limit:
                    shell_option['partition_level'] = partition_level + 1
                paths = _chunk_paths(piece, settings, audit, _LayerControl(),
                                     allow_partition=partition_level < partition_limit,
                                     **shell_option)
                _write_chunk(piece, settings, audit, pending, paths=paths, publish_layers=False)
            except PlanningError as error:
                error.details['attachment_piece'] = piece.id
                raise
            else:
                pending.replace(target)
                cache.record(piece, target)
                audit.emit("field_partition_piece_ready", "Saved completed attachment-piece paths",
                           data={"chunk":chunk.id, "piece":piece.id, "archive":str(target), "layout":layout})
            finally:
                pending.unlink(missing_ok=True)
        archives[number] = (target, to_chunk)
    return archives


@timed('geometry.write_prepared')
def _write_chunk(chunk, settings, audit, target, *, paths=None, publish_layers=True):
    """Persist complete prepared geometry plus atomic layer windows.

    A branch may have many expensive field-map sections.  Each completed
    layer is immediately consumable by the authoritative sequential planner,
    without waiting for a whole chunk or passing NumPy arrays through pipes.
    The final archive is retained for recovery and previous consumers.
    """
    count = 0
    layered = publish_layers and isinstance(audit, _WorkerAudit)
    layer_dir = audit.directory / 'prepared_layers' / chunk.id if layered else None
    if layered:
        layer_dir.mkdir(parents=True, exist_ok=True)
    layer_archive = None
    layer_number = None
    layer_count = 0
    layer_filename = None
    layer_serial = 0

    def write_record(archive, index, arrays, meta):
        for name, value in arrays.items():
            data = io.BytesIO()
            np.save(data, value, allow_pickle=False)
            archive.writestr(f"{index}/{name}.npy", data.getvalue())
        archive.writestr(f"{index}/meta.json", json.dumps(meta))

    def publish_layer():
        nonlocal layer_archive, layer_serial
        if layer_archive is None:
            return
        layer_archive.writestr('count.json', json.dumps(layer_count))
        layer_archive.close()
        # Only a finalized, closed archive becomes visible to the planner.
        ready = layer_filename.with_suffix('.snpaths')
        layer_filename.replace(ready)
        audit.pipe.send(('layer', int(layer_number), str(ready)))
        layer_serial += 1
        layer_archive = None

    try:
        with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            source = chunk_paths(chunk, settings, audit) if paths is None else paths
            for index, (path, mapped) in enumerate(source):
                count += 1
                arrays = {'source': path.points, 'points': mapped.points, 'normals': mapped.normals,
                          'scales': mapped.volume_scales, 'mapped_source': mapped.source_points}
                if path.extrusion is not None:
                    arrays['extrusion'] = path.extrusion
                if path.widths is not None:
                    arrays['widths'] = path.widths
                if mapped.thickness_scales is not None:
                    arrays['thickness_scales'] = mapped.thickness_scales
                meta = {'layer': path.layer, 'role': path.role, 'height': path.height,
                        'thickness': path.thickness, 'front': path.front, 'annular_axis': path.annular_axis, 'arrays': list(arrays)}
                write_record(archive, index, arrays, meta)
                if layered:
                    if layer_number != path.layer:
                        publish_layer()
                        layer_number, layer_count = path.layer, 0
                        # Repeated layer numbers can occur in unusual field
                        # charts. A stable publication ordinal guarantees that
                        # no earlier, already-consumed archive is overwritten.
                        layer_filename = layer_dir / f'part-{layer_serial:09d}-layer-{path.layer:09d}.pending'
                        layer_archive = zipfile.ZipFile(layer_filename, 'w', compression=zipfile.ZIP_DEFLATED,
                                                        compresslevel=1)
                    write_record(layer_archive, layer_count, arrays, meta)
                    layer_count += 1
                    if count == 1 or count % 24 == 0:
                        # Source/model coordinates, NOT machine-space nozzle
                        # coordinates.  Workers publish just a bounded visual
                        # sample; the complete path remains in .snpaths.
                        pts = np.asarray(mapped.points, dtype=float)
                        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts):
                            sample = pts[np.linspace(0, len(pts)-1,
                                                    min(96, len(pts)), dtype=int)]
                            preview = transform_points(chunk.to_part, sample).tolist()
                        else:
                            preview = []
                        audit.emit('prepared_path', 'Prepared geometry (not printed)', level='DEBUG',
                                   data={'chunk': chunk.id, 'path': index, 'layer': path.layer,
                                         'role': path.role, 'phase': 'geometry_only'},
                                   visual={'parallel_preparation': {'chunk': chunk.id, 'action': 'progress',
                                                                    'paths': count, 'layer': path.layer,
                                                                    'preview_path': preview}})
                elif publish_layers:
                    audit.emit('prepared_path', 'Independent chunk path prepared', level='DEBUG',
                               data={'chunk': chunk.id, 'path': index, **meta}, math=arrays)
            archive.writestr('count.json', json.dumps(count))
        if layered:
            publish_layer()
    finally:
        if layer_archive is not None:
            layer_archive.close()
    if not count:
        raise PlanningError('UNPRINTABLE_THIN_CHUNK', 'No deposition paths fit inside a chunk', chunk=chunk.id)


def read_paths(path):
    # Internal archive created in this run, never unpickle or execute payloads.
    with zipfile.ZipFile(path) as archive:
        count = json.loads(archive.read("count.json"))
        for index in range(count):
            meta = json.loads(archive.read(f"{index}/meta.json"))
            arrays = {name: np.load(io.BytesIO(archive.read(f"{index}/{name}.npy")), allow_pickle=False) for name in meta["arrays"]}
            front = tuple(meta['front']) if meta.get('front') is not None else None
            yield (PathSegment(arrays["source"], meta["layer"], meta["role"], meta["height"], arrays.get("extrusion"), meta["thickness"],widths=arrays.get('widths'), front=front, annular_axis=tuple(meta['annular_axis']) if meta.get('annular_axis') is not None else None),
                   MappedPath(arrays["points"], arrays["normals"], arrays["scales"], arrays["mapped_source"],arrays.get('thickness_scales')))


@timed('geometry.prepare_remaining')
def prepare_remaining(chunks,settings,audit,prepared,resume_source=None):
    """Serial geometry preflight; material state and machine routing stay ordered."""
    results=dict(prepared)
    early_fields = settings.fast_slicing and settings.instruction_shortcut_version >= 4
    if not settings.geometry_preflight and not early_fields:return results
    directory=audit.directory/'prepared';directory.mkdir(exist_ok=True)
    from .prepared_cache import PreparedCache
    cache=PreparedCache(settings,audit.directory,resume_source)
    for chunk in chunks:
        if not settings.geometry_preflight and not (chunk.classification or {}).get('field'):
            continue
        if chunk.homogeneity and _can_skip_section_layers(chunk, settings):
            continue
        if chunk.id in results:
            cache.record(chunk,results[chunk.id]);continue
        audit.checkpoint()
        target=directory/(chunk.id+'.snpaths')
        if cache.reuse(chunk,target):
            results[chunk.id]=target
            audit.emit('prepared_recovery','Recovered verified prepared chunk geometry',data={'chunk':chunk.id})
            continue
        with audit.scope(chunk=chunk.id,evaluation='geometry_preflight'):
            audit.emit('geometry_preflight','Preparing geometry before machine routing',data={'chunk':chunk.id})
            _write_chunk(chunk,settings,audit,target)
        results[chunk.id]=target
        cache.record(chunk,target)
    return results


class _WorkerAudit:
    def __init__(self, pipe, settings, stop, resume, directory, context, prepared_resume_source=None):
        self.pipe, self.settings, self.stop, self.resume = pipe, settings, stop, resume
        self.directory, self.context = Path(directory), context
        self.prepared_resume_source = prepared_resume_source
        self._fine_events = {}
        self.performance = None

    def checkpoint(self):
        if self.performance is not None:self.performance.progress()
        while not self.resume.wait(.1):
            if self.stop.is_set(): raise Cancelled()
        if self.stop.is_set(): raise Cancelled()

    def emit(self, stage, message, **kwargs):
        # The complete mapped points/flow/normals go into immutable prepared
        # path files.  Tens of thousands of repeated DEBUG inverse-map records
        # per field chunk used to saturate the worker IPC pipe and block both
        # geometry preparation and the planner's next ready branch.  Keep
        # periodic explicitly counted diagnostic samples instead of pretending
        # that omitted iterations are printed nozzle motion.
        if stage == 'inverse_map' and kwargs.get('level') == 'DEBUG':
            count = self._fine_events.get(stage, 0) + 1
            self._fine_events[stage] = count
            if count > 1 and count % 128:
                if count % 32 == 0:
                    self.checkpoint()
                return
            kwargs = dict(kwargs)
            kwargs['data'] = {**kwargs.get('data', {}),
                              'diagnostic_sample': count,
                              'diagnostic_sample_every': 128,
                              'complete_mapped_geometry_in_snpaths': True}
        self.checkpoint()
        self.pipe.send(("event", dict(self.context), stage, message, kwargs))

    def set_state(self, key, value):
        self.pipe.send(("state", key, value))

    @contextlib.contextmanager
    def scope(self, **kwargs):
        old = self.context; self.context = {**old, **kwargs}
        try:
            self.checkpoint()
            yield
        finally:
            self.context = old


def _worker_geometry(payload, mesh_fields):
    """Preserve the mesh data and metadata without serializing native caches."""
    result = copy.copy(payload)
    for name in mesh_fields:
        mesh = getattr(payload, name, None)
        if isinstance(mesh, trimesh.Trimesh):
            setattr(result, name, mesh.copy(include_cache=False, include_visual=False))
    return result


def _worker_exit(process, chunk):
    # A Windows pipe can close just before the process exit code is visible.
    process.join(timeout=.2)
    return PlanningError('CHUNK_WORKER_EXIT', 'Geometry worker disconnected before completing its chunk',
                         chunk=chunk.id, pid=process.pid, exitcode=process.exitcode)


def _pooled_worker(jobs, connection, settings, stop, resume, directory,
                   document=None, machine=None, component_meshes=None, ordered_motion=None,
                   prepared_resume_source=None, geometry_backlog=None):
    """Persistent geometry worker; one assigned chunk at a time.

    A bounded preparation error belongs to the assigned chunk. The owner
    reports it when consuming that chunk, and other tasks can finish.
    Unexpected worker failures still terminate the pool.
    """
    try:
        while not stop.is_set():
            try:
                task = jobs.get(timeout=.1)
            except queue.Empty:
                continue
            if task is None:
                return
            chunk, target = task
            audit = _WorkerAudit(connection, settings, stop, resume, directory,
                                 {"chunk": chunk.id, "chunk_frame": chunk.to_part.tolist(),
                                  "evaluation": "parallel_preparation"}, prepared_resume_source)
            try:
                geometry_worker_call(lambda: _write_chunk(chunk, settings, audit, target), audit, chunk.id)
            except PlanningError as exc:
                if stop.is_set():
                    return
                message = "failure" if isinstance(exc, Cancelled) else "chunk_failure"
                connection.send((message, exc.code, str(exc), traceback.format_exc(), exc.details))
                if isinstance(exc, Cancelled):
                    return
                continue
            except BaseException as exc:
                if not stop.is_set():
                    connection.send(("failure", getattr(exc, "code", "CHUNK_PREPARATION"),
                                     str(exc), traceback.format_exc(),
                                     getattr(exc, "details", {})))
                return
            # A completed .snpaths is executable input for the ordered
            # planner EVEN IF this worker has not yet finished speculative
            # isolated machine planning. Do not hold the parent-dependent
            # slicing thread hostage to a long branch IK search.
            connection.send(('geometry_done', chunk.id))
            if machine is not None and document is not None and chunk.parent is not None:
                # Geometry has finished. The same independent worker now
                # calculates a full valid joint programme against the child's
                # real curved attachment substrate, not merely path samples.
                try:
                    from .isolated_motion import preplan_chunk, MotionReuseDeclined, check_ordered_motion, check_speculative_opportunity
                    def motion_checkpoint():
                        audit.checkpoint()
                        check_ordered_motion(None if ordered_motion is None else ordered_motion[chunk.id])

                    check_speculative_opportunity(geometry_backlog)
                    motion_checkpoint()
                    motion = preplan_chunk(chunk, target, document, machine, settings,
                                           component_meshes, directory, motion_checkpoint)
                    connection.send(('motion_done', chunk.id, str(motion)))
                except (Cancelled, KeyboardInterrupt, SystemExit):
                    raise
                except (PlanningError, MotionReuseDeclined) as exc:
                    # A bounded isolated search or ideal-parent assumption
                    # failing does not prove the real printer cannot print.
                    # The prepared geometry remains available for ordinary
                    # sequential IK/support/collision planning.
                    connection.send(('motion_unavailable', chunk.id,
                                     getattr(exc, 'code', type(exc).__name__), str(exc)))
                except Exception as exc:
                    connection.send(('motion_unavailable', chunk.id,
                                     type(exc).__name__, str(exc)))
            connection.send(("done", chunk.id))
    finally:
        connection.close()


class ParallelPreparation:
    """Persistent, work-conserving pool of independent geometry preparers.

    Processes stay alive across assigned chunks. The coordinator supplies a
    fresh immutable task to a free worker immediately on 'done', without
    waiting for the planner to consume debug events. Shared machine motion,
    support, deposited material, branch-clearance and printer instructions
    remain exclusively on the sequential planner thread.
    """

    def __init__(self, chunks, settings, audit, *, document=None, machine=None,
                 component_meshes=None, cache=None, recovered=None, resume_source=None):
        self.chunks = list(chunks)
        self.settings, self.audit = settings, audit
        self.machine_preplanning = document is not None and machine is not None
        self._spawn = mp.get_context('spawn')
        self._ordered_motion = ({c.id: self._spawn.Event() for c in self.chunks}
                                if self.machine_preplanning else None)
        self.document, self.machine, self.component_meshes = document, machine, component_meshes
        self.motion_results = {}
        self.motion_unavailable = {}
        self.chunk_slots = {}
        self.selected = frozenset(c.id for c in chunks)
        self._cache = cache
        self._resume_source = resume_source
        self._recovered = dict(recovered or {})
        self.results = dict(self._recovered)
        self._published = set(self._recovered)
        self._layers = {c.id: [] for c in chunks}
        self._chunk_failures = {}
        # Diagnostic output is best-effort. Completion and layer publication
        # must never block behind a GUI/SQLite consumer busy routing a contour.
        self._messages = queue.Queue()
        self._dropped_diagnostics = 0
        self._stopping = threading.Event()
        self._finished = threading.Event()
        self._failure = None
        self._thread = threading.Thread(target=self._produce,
                                        name="SnSlicerGeometryPreparation", daemon=True)
        self._thread.start()

    def _enqueue(self, message):
        if self._stopping.is_set() or self.audit.cancel.is_set():
            return
        # The exact mapped paths live in immutable archives, not in these
        # auxiliary audit messages. Drop only optional event telemetry if the
        # owner thread cannot keep up; NEVER block worker scheduling or drop
        # layer, start, done, state or failure lifecycle information.
        if message[0] == "event" and self._messages.qsize() >= 2048:
            self._dropped_diagnostics += 1
            return
        self._messages.put_nowait(message)

    @staticmethod
    def _source_preview(chunk):
        vertices = np.asarray(chunk.mesh.vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
            return []
        cloud = transform_points(chunk.to_part, vertices[
            np.linspace(0, len(vertices) - 1, min(len(vertices), 1400), dtype=int)])
        return cloud.tolist()

    def _produce(self):
        ctx = self._spawn
        stop, resume = ctx.Event(), ctx.Event()
        resume.set()
        pending_chunks = [c for c in self.chunks if c.id not in self._recovered]
        pending = iter(pending_chunks)
        remaining_geometry = len(pending_chunks)
        geometry_backlog = ctx.Event()
        if remaining_geometry:geometry_backlog.set()
        workers = {}
        try:
            document = _worker_geometry(self.document, ('mesh',)) if self.document is not None else None
            for slot in range(min(int(self.settings.parallel_workers), len(pending_chunks))):
                parent_events, child_events = ctx.Pipe(duplex=False)
                jobs = ctx.Queue(maxsize=1)
                process = ctx.Process(target=_pooled_worker,
                                      args=(jobs, child_events, self.settings, stop, resume,
                                            str(self.audit.directory), document,
                                            self.machine, self.component_meshes,
                                            self._ordered_motion, self._resume_source, geometry_backlog), daemon=True)
                try:
                    process.start()
                except BaseException:
                    child_events.close()
                    parent_events.close()
                    jobs.cancel_join_thread()
                    jobs.close()
                    raise
                child_events.close()
                workers[parent_events] = {"process": process, "jobs": jobs,
                                          "slot": slot, "active": None}

            def assign_next(worker):
                nonlocal remaining_geometry
                chunk = next(pending, None)
                if chunk is None:
                    worker["active"] = None
                    return False
                directory = (self.audit.directory / 'prepared'
                             if self._cache is not None else self.audit.directory)
                target = directory / (chunk.id + ".snpaths")
                self.chunk_slots[chunk.id] = worker['slot']
                # A per-worker single-job queue keeps the IPC feeder from
                # blocking the coordinator while serializing a large mesh.
                task = _worker_geometry(chunk, ('mesh', 'part_mesh', 'substrate', 'skin_context'))
                key = None
                if self._cache is not None:
                    task.homogeneity = tuple(copy.copy(region) for region in chunk.homogeneity)
                    key = self._cache.key(task)
                worker["active"] = (chunk, target, key)
                remaining_geometry-=1
                if remaining_geometry==0:geometry_backlog.clear()
                worker["jobs"].put_nowait((task, str(target)))
                self._enqueue(("start", chunk.id, worker["slot"],
                               self._source_preview(chunk)))
                return True

            for worker in workers.values():
                assign_next(worker)

            while any(w["active"] is not None for w in workers.values()):
                if self._stopping.is_set() or self.audit.cancel.is_set():
                    break
                if self.audit.pause.is_set():
                    resume.set()
                else:
                    resume.clear()
                active_pipes = [pipe for pipe, w in workers.items()
                                if w["active"] is not None]
                ready = multiprocessing.connection.wait(active_pipes, timeout=.05)
                for pipe in ready:
                    worker = workers[pipe]
                    if worker["active"] is None:
                        continue
                    process = worker["process"]
                    chunk, target, key = worker["active"]
                    for _ in range(32):
                        try:
                            if not pipe.poll():
                                break
                            message = pipe.recv()
                        except (EOFError, BrokenPipeError) as exc:
                            raise _worker_exit(process, chunk) from exc
                        if message[0] in ("event", "state"):
                            self._enqueue((message[0], worker["slot"], *message[1:]))
                        elif message[0] in ("failure", "chunk_failure"):
                            details = {**message[4], "chunk": chunk.id,
                                       "worker_traceback": message[3]}
                            failure = PlanningError(message[1], f"{chunk.id}: {message[2]}", **details)
                            if message[0] == "failure":
                                raise failure
                            self._enqueue(("chunk_failure", chunk.id, worker["slot"], failure))
                            assign_next(worker)
                            break
                        elif message[0] == "layer":
                            self._enqueue(("layer", chunk.id, worker["slot"],
                                           message[1], Path(message[2])))
                        elif message[0] == 'geometry_done':
                            if message[1] != chunk.id or not target.is_file():
                                raise PlanningError('CHUNK_WORKER_OUTPUT',
                                    'Worker announced missing prepared geometry', chunk=chunk.id)
                            if self._cache is not None:
                                self._cache.record(chunk, target, key=key)
                            self.results[chunk.id] = target
                            self._enqueue(('geometry_done', chunk.id, worker['slot'], target))
                        elif message[0] == 'motion_done':
                            if message[1] != chunk.id or not Path(message[2]).is_file():
                                raise PlanningError('CHUNK_WORKER_OUTPUT',
                                    'Worker published missing or mislabeled machine instructions',
                                    chunk=chunk.id)
                            self.motion_results[chunk.id] = Path(message[2])
                            self._enqueue(('motion_done', chunk.id, worker['slot'],
                                           len(self.motion_results)))
                        elif message[0] == 'motion_unavailable':
                            self.motion_unavailable[chunk.id] = (message[2], message[3])
                            self._enqueue(('motion_unavailable', chunk.id,
                                           worker['slot'], message[2], message[3]))
                        elif message[0] == "done":
                            if len(message) < 2 or message[1] != chunk.id:
                                raise PlanningError("CHUNK_WORKER_OUTPUT",
                                                    "Geometry worker completed an unexpected chunk",
                                                    expected=chunk.id, received=message[1:])
                            if not target.is_file():
                                raise PlanningError("CHUNK_WORKER_OUTPUT",
                                                    "Worker completed without paths", chunk=chunk.id)
                            self.results[chunk.id] = target
                            self._enqueue(("done", chunk.id, worker["slot"], target))
                            # Immediately send the NEXT chunk to this SAME
                            # long-lived process. No owner-thread drain or
                            # GUI redraw is required to reuse the worker.
                            assign_next(worker)
                            break
                        else:
                            raise PlanningError("CHUNK_WORKER_PROTOCOL",
                                                "Unrecognized geometry worker response",
                                                chunk=chunk.id, kind=repr(message[0]))
                    if worker["active"] is not None and not process.is_alive():
                        try:
                            buffered = pipe.poll()
                        except (EOFError, BrokenPipeError) as exc:
                            raise _worker_exit(process, worker['active'][0]) from exc
                        if not buffered:
                            raise _worker_exit(process, worker['active'][0])
        except BaseException as exc:
            self._failure = exc
            self._failure_traceback = traceback.format_exc()
        finally:
            stop.set()
            resume.set()
            for pipe, worker in workers.items():
                process, jobs = worker["process"], worker["jobs"]
                if process.is_alive():
                    try:
                        jobs.put_nowait(None)
                    except queue.Full:
                        pass
                process.join(timeout=.2)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
                pipe.close()
                # Cancellation must not wait for a blocked Queue feeder if a
                # native mesher had to be terminated before accepting a task.
                jobs.cancel_join_thread()
                jobs.close()
            self._finished.set()

    def drain(self, max_items=256):
        """Transfer worker records to the authoritative audit on its owner thread."""
        for _ in range(max_items):
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            kind = message[0]
            if kind == "event":
                _, slot, context, stage, description, kwargs = message
                from .audit import _context
                token = _context.set(context)
                try:
                    if "parallel_preparation" in (kwargs.get("visual") or {}):
                        kwargs = dict(kwargs)
                        kwargs["visual"] = dict(kwargs["visual"])
                        kwargs["visual"]["parallel_preparation"] = {
                            **kwargs["visual"]["parallel_preparation"],
                            "slot": slot}
                    elif stage in ("tetrahedralize", "field_domain", "rotation_field",
                                   "substrate", "deformation", "strategy", "section", "layer_paths"):
                        # Surface genuinely costly non-path preparation work
                        # so a meshing worker is not mistaken for an idle head.
                        kwargs = dict(kwargs)
                        kwargs["visual"] = {**(kwargs.get("visual") or {}),
                            "parallel_preparation": {"slot": slot, "chunk": context.get("chunk"),
                                                     "action": "stage", "stage": stage,
                                                     "message": description}}
                    self.audit.emit(stage, description, **kwargs)
                finally:
                    _context.reset(token)
            elif kind == "state":
                self.audit.set_state(f"preparation/{message[2]}", message[3])
            elif kind == "layer":
                _, chunk, slot, layer, path = message
                self._layers[chunk].append(path)
                self.audit.emit('prepared_layer', 'Independent chunk layer ready for ordered insertion',
                                data={'chunk': chunk, 'layer': layer,
                                      'prepared_layers': len(self._layers[chunk]),
                                      'phase': 'geometry_only'},
                                visual={'parallel_preparation': {'slot': slot, 'chunk': chunk,
                                                                 'action': 'progress',
                                                                 'layer': layer,
                                                                 'layers': len(self._layers[chunk])}})
            elif kind == 'geometry_done':
                _, chunk, slot, path = message
                self._published.add(chunk)
                self.audit.set_state('prepared_chunks', {k: str(v) for k,v in self.results.items()})
                self.audit.emit('parallel_geometry_ready',
                                'Complete mapped geometry is ready independently of unfinished IK work',
                                data={'chunk': chunk, 'slot': slot, 'path': str(path)})
            elif kind == 'motion_done':
                _, chunk, slot, _ = message
                self.audit.emit('parallel_machine_ready',
                    'Complete isolated printer instructions calculated against the real curved parent substrate',
                    data={'chunk':chunk,'slot':slot,'phase':'isolated_machine_prevalidated',
                          'printed_parent_attachment_match_pending':True,'per_instruction_insertion_revalidation':False},
                    visual={'parallel_preparation':{'slot':slot,'chunk':chunk,'action':'stage',
                                                    'stage':'machine instructions ready'}})
            elif kind == 'motion_unavailable':
                _, chunk, slot, code, explanation = message
                self.audit.emit('parallel_machine_fallback',
                    'Isolated motion search incomplete; retain completed geometry for ordered machine planning',
                    level='WARNING',data={'chunk':chunk,'slot':slot,
                                          'code':code,'reason':explanation})
            elif kind == "chunk_failure":
                _, chunk, slot, failure = message
                self._chunk_failures[chunk] = failure
                self.audit.emit("parallel_chunk_failed", "Chunk geometry preparation stopped",
                                level="WARNING", data={"chunk": chunk, "slot": slot, "code": failure.code,
                                                       "phase": "geometry_preparation"})
            elif kind in ("start", "done"):
                _, chunk, slot, *rest = message
                action = "start" if kind == "start" else "done"
                if kind == "done":
                    self._published.add(chunk)
                    self.audit.set_state("prepared_chunks", {k: str(v) for k,v in self.results.items()})
                visual = {"slot": slot, "chunk": chunk, "action": action}
                if kind == "start" and rest:
                    visual["outline_points"] = rest[0]
                self.audit.emit("parallel_worker", f"Preparation worker {slot+1} {action}: {chunk}",
                                data={"chunk": chunk, "slot": slot, "phase": "geometry_only", "action": action},
                                visual={"parallel_preparation": visual})
        if self._failure is not None:
            failure = self._failure
            if isinstance(failure, PlanningError):
                raise failure
            raise PlanningError("PARALLEL_PREPARATION", "Parallel geometry preparation failed",
                                cause=repr(failure),
                                worker_traceback=getattr(self, "_failure_traceback", "")) from failure

    def iter_paths(self, chunk_id):
        """Yield closed layer archives as they arrive, never speculative motion.

        The streaming iterator preserves source order and the global planner
        retains every collision, deposition-support and motion check. A
        bounded geometry error is raised when its chunk's ready layers end.
        """
        if chunk_id not in self.selected:
            raise KeyError(chunk_id)
        if chunk_id in self._recovered:
            yield from read_paths(self._recovered[chunk_id])
            return
        index = 0
        while True:
            self.drain(256)
            layers = self._layers[chunk_id]
            if index < len(layers):
                path = layers[index]
                index += 1
                yield from read_paths(path)
                continue
            if chunk_id in self._chunk_failures:
                raise self._chunk_failures[chunk_id]
            if chunk_id in self._published:
                return
            self.audit.checkpoint()
            if self._finished.is_set() and self._messages.empty():
                raise PlanningError('CHUNK_WORKER_OUTPUT',
                                    'Worker stopped without publishing the final geometry layer',
                                    chunk=chunk_id)
            self._wait_for_geometry()

    @timed('parallel.geometry_worker_wait')
    def _wait_for_geometry(self):
        self._finished.wait(.03)

    def use_ordered_motion(self, chunk_id):
        """Release a worker from redundant motion calculations for this chunk."""
        if self._ordered_motion is not None:
            self._ordered_motion[chunk_id].set()

    def wait_for(self, chunk_id):
        if chunk_id not in self.selected:
            raise KeyError(chunk_id)
        while chunk_id not in self._published:
            self.drain()
            if chunk_id in self._chunk_failures:
                raise self._chunk_failures[chunk_id]
            if chunk_id in self._published:
                break
            self.audit.checkpoint()
            if self._finished.is_set() and self._messages.empty():
                raise PlanningError("CHUNK_WORKER_OUTPUT", "Geometry worker finished without required chunk",
                                    chunk=chunk_id)
            self._wait_for_geometry()
        self.drain()
        return self.results[chunk_id]

    @property
    def running(self):
        return not self._finished.is_set()

    def close(self):
        self._stopping.set()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            # No child process can be abandoned: _produce checks _stopping
            # at every poll and its finally block terminates remaining jobs.
            self._finished.wait(5)


@timed('parallel.prepare')
def prepare_parallel(chunks, settings, audit, report, *, stream=False,
                     document=None, machine=None, component_meshes=None,
                     resume_source=None):
    """Prepare independent paths concurrently, or stream them to the planner.

    stream=False retains the old all-prepared return contract for callers that
    require geometry preflight. With stream=True machine planning may proceed
    as soon as the next dependency-ready chunk's paths have completed.
    """
    eligible = {r["id"] for r in report["chunks"]
                if r.get("preparation_eligible", r["eligible"])}
    # A certified block-repetition shortcut requires a live skippable path
    # cursor; preparing that chunk in advance would disable its speedup.
    full_machine = machine is not None and document is not None
    selected = [c for c in chunks if c.id in eligible
                and ((c.parent is not None and c.substrate is not None)
                     if full_machine else not (settings.fast_slicing
                                               and c.homogeneity
                                               and _can_skip_section_layers(c, settings)))]
    if settings.instruction_shortcut_version >= 7 and settings.fast_slicing:
        from .homogeneity import covers_whole_chunk
        selected = [c for c in selected if not (_can_skip_section_layers(c, settings)
                                                and covers_whole_chunk(c, settings))]
    # Even one worker can prepare a future certified domain while the owner
    # regenerates a saved prefix or routes an earlier chunk.
    minimum = 1 if full_machine or stream else 2
    if not settings.parallel_slicing or len(selected) < minimum or settings.parallel_workers < minimum:
        audit.emit("parallel", "Sequential geometry preparation selected",
                   data={"enabled": settings.parallel_slicing, "eligible_chunks": len(selected)})
        return None if stream else {}
    audit.emit('parallel',
               ('Preparing complete machine instructions concurrently against each curved virtual parent substrate'
                if full_machine else 'Preparing geometry concurrently; machine deposition checks stay ordered'),
               data={'workers':settings.parallel_workers, 'chunks':[c.id for c in selected],
                     'pipelined':bool(stream), 'machine_routes_parallel':full_machine,
                     'virtual_parent_surface':full_machine,
                     'printed_parent_anchors_checked_at_insertion':full_machine, 'per_instruction_reverification_at_insertion':False})
    from .prepared_cache import PreparedCache
    directory = audit.directory / 'prepared'
    directory.mkdir(exist_ok=True)
    cache = PreparedCache(settings, audit.directory, resume_source,
                          index_name='prepared-parallel-cache.json')
    recovered = {}
    if resume_source is not None and not full_machine:
        for chunk in selected:
            path = directory / (chunk.id + '.snpaths')
            if cache.reuse(chunk, path):
                recovered[chunk.id] = path
                audit.emit('prepared_recovery', 'Recovered verified worker-prepared geometry',
                           data={'chunk': chunk.id})
    producer = ParallelPreparation(selected, settings, audit,
                                   document=document, machine=machine,
                                   component_meshes=component_meshes,
                                   cache=cache, recovered=recovered, resume_source=resume_source)
    if stream:
        return producer
    try:
        for chunk in selected:
            producer.wait_for(chunk.id)
        while not producer._messages.empty():
            producer.drain()
        return dict(producer.results)
    finally:
        producer.close()
