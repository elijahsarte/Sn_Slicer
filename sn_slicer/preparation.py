"""Independent chunk geometry preparation; machine routing stays ordered.

The equivalence argument is a data-dependency proof: F(mesh, fixed attachment,
settings) reads no joints, deposited material, sibling paths, or output from a
previous chunk. Concurrent calls therefore commute. This is not a claim that
two independent machine-motion searches, or different native-library versions,
would produce the same job. Only built-in geometry preparation is admitted.
"""
from __future__ import annotations

import contextlib
import io
import json
import multiprocessing as mp
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import trimesh

from .audit import Cancelled, PlanningError
from .conventional import PathSegment, conventional_paths, external_paths
from .contours import classify_contour
from .field import IdentityField, MappedPath, RotationField
from .geometry import polygons, section
from .chunks import _unsupported
from .solid_boolean import boolean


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
    if len(chunks) <= 64 and not reasons:
        for i, a in enumerate(meshes):
            for b in meshes[i+1:]:
                audit.checkpoint()
                if np.any(a.bounds[1] < b.bounds[0]-1e-6) or np.any(b.bounds[1] < a.bounds[0]-1e-6):
                    continue
                try:
                    intersection = boolean([a, b], "intersection")
                    if len(intersection.faces):
                        # Contact-only intersections have zero volume. Compute
                        # the signed tetrahedral sum without asking trimesh for
                        # a centre of mass (undefined for a zero-volume skin).
                        triangles = intersection.triangles-intersection.vertices[0]
                        overlap = abs(float(np.einsum("ij,ij->i", triangles[:,0], np.cross(triangles[:,1],triangles[:,2])).sum()/6))
                    else:
                        overlap = 0.
                    max_overlap = max(max_overlap, overlap)
                    if overlap > tolerance:
                        reasons.append("Chunk interiors overlap")
                except Exception as exc:
                    reasons.append("Cannot establish disjoint interiors: "+str(exc))
    if not transition_ids:
        reasons.append("No intermediate chunk-frame transformation")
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
                        "reasons": reasons or ([] if c.id in transition_ids else ["No frame transition for this chunk"])})
    report = {"scope": "chunk fields, sections, perimeters, infill and inverse mapping only",
              "proof": "Each call reads only immutable chunk geometry, fixed substrate and settings; results consumed in original order. IK, collision occupancy and travel remain sequential.",
              "volume_error": volume_error, "overlap_volume": max_overlap, "predicate_tolerance_mm3": tolerance,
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


class ChunkPathStream:
    def __init__(self, chunk, settings, audit):
        self.control = _LayerControl()
        self.iterator = _chunk_paths(chunk, settings, audit, self.control)
        self.can_skip = bool(chunk.classification is not None and not chunk.classification['field']
                             and settings.backend == 'builtin' and settings.instruction_shortcut_version >= 3)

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


def chunk_paths(chunk, settings, audit):
    return ChunkPathStream(chunk, settings, audit)


def _chunk_paths(chunk, settings, audit, control):
    classification = chunk.classification or classify_chunk(chunk, settings)
    use_field = classification["field"]
    if use_field:
        from .field_charts import prepare_field_chart
        deformation=prepare_field_chart(chunk,settings,audit)
    else:deformation=IdentityField(chunk.mesh)
    audit.emit("strategy", f"{chunk.id}: {'rotation-field domain' if use_field else 'conventional domain'}",
               data=classification)
    generator = conventional_paths if settings.backend == "builtin" else external_paths
    paths=(conventional_paths(deformation.mesh,settings,audit,centered_sections=True,
                              homogeneous=chunk.homogeneity if settings.instruction_shortcut_version >= 2 and settings.fast_slicing else (),
                              control=control,internal_bottom=chunk.internal_bottom,
                              internal_top=chunk.internal_top,layer_offset=chunk.layer_offset,
                              skin_context=chunk.skin_context)
           if settings.backend=='builtin' and isinstance(deformation,IdentityField) else
           conventional_paths(deformation.mesh,settings,audit,adaptive_gaps=True)
           if settings.backend=='builtin' else generator(deformation.mesh,settings,audit))
    for index, path in enumerate(paths):
        with audit.scope(chunk=chunk.id, layer=path.layer, contour=index+control.contour_offset, evaluation="prepare_path"):
            mapped = deformation.map_path(path.points, settings, audit, thickness=path.thickness)
        # Never suspend a context-variable scope across a generator yield: a
        # cancelled worker can later finalize its iterator on another thread.
        yield path, mapped


def _write_chunk(chunk, settings, audit, target):
    count = 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for index, (path, mapped) in enumerate(chunk_paths(chunk, settings, audit)):
            count += 1
            arrays = {"source": path.points, "points": mapped.points, "normals": mapped.normals,
                      "scales": mapped.volume_scales, "mapped_source": mapped.source_points}
            if path.extrusion is not None:
                arrays["extrusion"] = path.extrusion
            if path.widths is not None:arrays['widths']=path.widths
            if mapped.thickness_scales is not None:arrays['thickness_scales']=mapped.thickness_scales
            meta = {"layer": path.layer, "role": path.role, "height": path.height, "thickness": path.thickness, "arrays": list(arrays)}
            for name, value in arrays.items():
                data = io.BytesIO(); np.save(data, value, allow_pickle=False)
                archive.writestr(f"{index}/{name}.npy", data.getvalue())
            archive.writestr(f"{index}/meta.json", json.dumps(meta))
            audit.emit("prepared_path", "Independent chunk path prepared", level="DEBUG", data={"chunk": chunk.id, "path": index, **meta}, math=arrays)
        archive.writestr("count.json", json.dumps(count))
    if not count:
        raise PlanningError("UNPRINTABLE_THIN_CHUNK", "No deposition paths fit inside a chunk", chunk=chunk.id)


def read_paths(path):
    # Internal archive created in this run, never unpickle or execute payloads.
    with zipfile.ZipFile(path) as archive:
        count = json.loads(archive.read("count.json"))
        for index in range(count):
            meta = json.loads(archive.read(f"{index}/meta.json"))
            arrays = {name: np.load(io.BytesIO(archive.read(f"{index}/{name}.npy")), allow_pickle=False) for name in meta["arrays"]}
            yield (PathSegment(arrays["source"], meta["layer"], meta["role"], meta["height"], arrays.get("extrusion"), meta["thickness"],widths=arrays.get('widths')),
                   MappedPath(arrays["points"], arrays["normals"], arrays["scales"], arrays["mapped_source"],arrays.get('thickness_scales')))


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
        if settings.fast_slicing and settings.instruction_shortcut_version >= 3 and chunk.homogeneity:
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
    def __init__(self, pipe, settings, stop, resume, directory, context):
        self.pipe, self.settings, self.stop, self.resume = pipe, settings, stop, resume
        self.directory, self.context = Path(directory), context

    def checkpoint(self):
        while not self.resume.wait(.1):
            if self.stop.is_set(): raise Cancelled()
        if self.stop.is_set(): raise Cancelled()

    def emit(self, stage, message, **kwargs):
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


def _worker(chunk, settings, connection, stop, resume, directory, target):
    audit = _WorkerAudit(connection, settings, stop, resume, directory,
                         {"chunk": chunk.id, "chunk_frame": chunk.to_part.tolist(), "evaluation": "parallel_preparation"})
    try:
        _write_chunk(chunk, settings, audit, target)
        connection.send(("done",))
    except BaseException as exc:
        connection.send(("failure", getattr(exc, "code", "CHUNK_PREPARATION"), str(exc),
                         traceback.format_exc(), getattr(exc, "details", {})))
    finally:
        connection.close()


def prepare_parallel(chunks, settings, audit, report):
    eligible = {r["id"] for r in report["chunks"] if r["eligible"]}
    selected = [c for c in chunks if c.id in eligible
                and not (settings.fast_slicing and settings.instruction_shortcut_version >= 3 and c.homogeneity)]
    if not settings.parallel_slicing or len(selected) < 2 or settings.parallel_workers < 2:
        audit.emit("parallel", "Sequential geometry preparation selected", data={"enabled": settings.parallel_slicing, "eligible_chunks": len(selected)})
        return {}
    # Isolated processes avoid the GIL and shared native TetGen/VTK state.
    ctx = mp.get_context("spawn")
    stop, resume = ctx.Event(), ctx.Event(); resume.set()
    running, results = [], {}
    pending = iter(selected)
    audit.emit("parallel", "Preparing certified chunks concurrently; machine routes remain ordered", data={"workers": settings.parallel_workers, "chunks": [c.id for c in selected]})
    def start_one():
        chunk = next(pending, None)
        if chunk is None: return False
        parent, child = ctx.Pipe(duplex=False)
        target = audit.directory/(chunk.id+".snpaths")
        process = ctx.Process(target=_worker, args=(chunk, settings, child, stop, resume, str(audit.directory), str(target)), daemon=True)
        process.start(); child.close()
        running.append((process, parent, chunk, target))
        slot = next(i for i in range(settings.parallel_workers) if i not in slots.values())
        slots[chunk.id] = slot
        point = chunk.mesh.vertices[np.argmin(chunk.mesh.vertices[:, 2])]
        audit.emit("parallel_worker", f"Worker {slot+1} started {chunk.id}",
                   visual={"parallel_nozzle": {"slot": slot, "chunk": chunk.id, "action": "start",
                                               "points": [point @ chunk.to_part[:3, :3].T + chunk.to_part[:3, 3]],
                                               "up": chunk.to_part[:3, 2]}})
        return True
    slots = {}
    try:
        for _ in range(min(settings.parallel_workers, len(selected))): start_one()
        while running:
            if audit.cancel.is_set(): raise Cancelled()
            if audit.pause.is_set(): resume.set()
            else: resume.clear()
            progressed = False
            for task in list(running):
                process, pipe, chunk, target = task
                for _ in range(64):
                    if not pipe.poll(): break
                    progressed = True
                    try: message = pipe.recv()
                    except EOFError:
                        raise PlanningError("CHUNK_WORKER_EXIT", "Geometry worker exited without completing", chunk=chunk.id)
                    if message[0] == "event":
                        _, context, stage, text, kwargs = message
                        if stage == "prepared_path" and (audit.settings.visual_enabled or audit.settings.record_replay):
                            points = kwargs["math"]["points"]
                            indices = np.linspace(0, len(points)-1, min(96, len(points)), dtype=int)
                            kwargs["visual"] = {"parallel_nozzle": {"slot": slots[chunk.id], "chunk": chunk.id,
                                                  "action": "path", "points": points[indices] @ chunk.to_part[:3, :3].T + chunk.to_part[:3, 3],
                                                  "up": kwargs["math"]["normals"][0] @ chunk.to_part[:3, :3].T}}
                        # Record original evaluation context without an extra
                        # begin-event for every transported mathematical record.
                        from .audit import _context
                        token = _context.set(context)
                        try: audit.emit(stage, text, **kwargs)
                        finally: _context.reset(token)
                    elif message[0] == "state":
                        audit.set_state(f"preparation/{chunk.id}/{message[1]}", message[2])
                    elif message[0] == "failure":
                        details = {**message[4], "chunk": chunk.id, "worker_traceback": message[3]}
                        raise PlanningError(message[1], f"{chunk.id}: {message[2]}", **details)
                    elif message[0] == "done":
                        process.join(timeout=2); pipe.close(); running.remove(task)
                        results[chunk.id] = target
                        audit.set_state("prepared_chunks", {k: str(v) for k, v in results.items()})
                        slot = slots.pop(chunk.id)
                        audit.emit("parallel_worker", f"Worker {slot+1} finished {chunk.id}",
                                   visual={"parallel_nozzle": {"slot": slot, "chunk": chunk.id, "action": "done"}})
                        start_one(); break
                if task in running and not process.is_alive() and not pipe.poll():
                    raise PlanningError("CHUNK_WORKER_EXIT", "Geometry worker terminated", chunk=chunk.id, exitcode=process.exitcode)
            if not progressed: time.sleep(.01)
        return results
    finally:
        stop.set(); resume.set()
        for process, pipe, _, _ in running:
            process.join(timeout=.2)
            if process.is_alive(): process.terminate(); process.join(timeout=2)
            pipe.close()
