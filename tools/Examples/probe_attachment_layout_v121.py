"""Prepare one exact attachment layout and optionally route it from a saved boundary."""

import argparse
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np


def _oblique_layout(chunk, settings, audit, tilt):
    from itertools import combinations
    from sn_slicer.attachment_partition import _attachment_centers, _attachment_faces, _fit_partition, _material_components
    from sn_slicer.math3d import unit
    from sn_slicer.solid_boolean import manifold_solid

    tolerance = min(1e-6, settings.chord_tolerance*1e-3)
    faces = _attachment_faces(chunk.mesh, chunk.substrate, tolerance, audit)
    roots = _attachment_centers(chunk.mesh, faces, audit)
    if len(roots) < 2:
        return []
    first, second = max(combinations(roots, 2), key=lambda sites: np.linalg.norm(sites[1]-sites[0]))
    between = unit(second-first)
    centered = chunk.mesh.vertices-chunk.mesh.vertices.mean(axis=0)
    lateral = centered-(centered@between)[:, None]*between
    _, directions = np.linalg.eigh(lateral.T @ lateral)
    axis = directions[:, -1]
    axis = axis-(axis@between)*between
    if np.linalg.norm(axis) < 1e-8 or not 0 < abs(tilt) < 90:
        return []
    axis = unit(axis)
    axis *= np.sign(axis[np.argmax(abs(axis))])
    angle = np.deg2rad(tilt)
    normal = unit(np.cos(angle)*between+np.sin(angle)*axis)
    origin = (first+second)*.5
    solid = manifold_solid(chunk.mesh)
    front, back = solid.split_by_plane(tuple(normal), float(normal@origin))
    from trimesh import Trimesh
    pieces = []
    for body in (back, front):
        mesh = body.to_mesh64()
        components = _material_components(Trimesh(np.asarray(mesh.vert_properties)[:, :3],
                                                  np.asarray(mesh.tri_verts), process=False), audit)
        if not components:
            return []
        pieces.extend(components)
    return _fit_partition(chunk, pieces, tolerance, audit)


def run(args):
    sys.path.insert(0, str(args.engine.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.attachment_partition import attachment_layouts, rejoining_attachment_layout
    from sn_slicer.audit import Audit, PlanningError, json_value
    from sn_slicer.chunks import decompose
    from sn_slicer.performance import Performance, _active
    from sn_slicer.planner import Planner
    from sn_slicer.preparation import _partition_paths, _prepare_chart_pieces
    from sn_slicer.recovery import load_saved_slice

    saved = load_saved_slice(args.journal)
    resume = saved.at(args.boundary)
    if len(resume.instructions) != args.boundary or resume.checkpoint.get('edge_position') is not None:
        raise ValueError('Expected an exact prior whole-contour checkpoint')
    args.output.mkdir(parents=True, exist_ok=False)
    audit = Audit(saved.settings, args.output)
    profile = Performance(audit.directory, audit.performance_context)
    audit.performance = profile
    token = _active.set(profile)
    outcome = {'revision': ALGORITHM_REVISION, 'source_sha256': saved.document.digest,
               'boundary': args.boundary, 'layout': args.layout, 'crown': args.crown,
               'supported_core': args.supported_core, 'oblique_degrees': args.oblique_degrees, 'paths': 0,
               'geometry_ready': False, 'complete_layout': False}
    planner = None
    try:
        chunks = decompose(saved.document.mesh, saved.settings, audit)
        chunk = next(item for item in chunks if item.id == args.chunk)
        if args.crown:
            outer = rejoining_attachment_layout(chunk, saved.settings, 1e-6, audit, refine_height=True)
            chunk = next(piece for piece, _ in outer if piece.after)
        settings = saved.settings
        if args.oblique_degrees is not None:
            pieces = _oblique_layout(chunk, settings, audit, args.oblique_degrees)
        elif args.supported_core:
            from sn_slicer.attachment_partition import attached_core_layout
            pieces = attached_core_layout(chunk, settings, audit)
        else:
            layouts = attachment_layouts(chunk, settings, audit, include_rejoining=False)
            pieces = next(islice(layouts, args.layout-1, args.layout), [])
        if not pieces:
            raise PlanningError('DIAGNOSTIC_LAYOUT_UNAVAILABLE', 'No certified geometry at the requested ordinal')
        outcome['pieces'] = [{'id': piece.id, 'volume': piece.mesh.volume, 'faces': len(piece.mesh.faces)}
                             for piece, _ in pieces]
        archives = _prepare_chart_pieces(chunk, settings, audit, pieces, args.layout, False)
        outcome['geometry_ready'] = True
        if args.route:
            planner = Planner(saved.document, saved.machine, settings, audit, resume.component_meshes)
            planner._restore_prefix(resume)
            planner._context.update(chunk=chunk.id)
            material_area = np.pi*(saved.machine.filament_diameter/2)**2
            stream = _partition_paths(chunk, audit, archives, args.layout)
            for i, (path, mapped) in enumerate(stream):
                if args.max_paths is not None and i == args.max_paths:
                    break
                outcome['active_path'] = i
                with audit.scope(chunk=chunk.id, layer=path.layer, contour=i, evaluation='toolpath'):
                    if not planner._plan_path(chunk, path, mapped, material_area, i):
                        break
                outcome['paths'] += 1
            else:
                outcome['complete_layout'] = True
        profile.status = 'complete'
    except PlanningError as exc:
        outcome['error'] = {'code': exc.code, 'message': str(exc), 'details': exc.details}
        profile.status = 'failed'
    finally:
        if planner is not None:
            additions = planner.plan.instructions[args.boundary:]
            outcome['new_commands'] = len(additions)
            outcome['extrusion_count'] = sum(c.kind == 'extrude' for c in additions)
            outcome['filament_mm'] = sum(c.extrusion for c in additions if c.kind == 'extrude')
            planner.kinematics.close_numeric_workers()
        (args.output/'result.json').write_text(json.dumps(json_value(outcome), indent=2)+'\n', encoding='utf-8')
        _active.reset(token)
        profile.write()
        audit.close()
    return int('error' in outcome)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('engine', 'journal', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--chunk', required=True)
    parser.add_argument('--boundary', type=int, required=True)
    parser.add_argument('--layout', type=int, default=1)
    parser.add_argument('--crown', action='store_true')
    parser.add_argument('--supported-core', action='store_true')
    parser.add_argument('--oblique-degrees', type=float)
    parser.add_argument('--route', action='store_true')
    parser.add_argument('--max-paths', type=int)
    raise SystemExit(run(parser.parse_args()))
