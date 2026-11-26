"""Replay one prepared wall against the actual chronological journal prefix."""

import argparse
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np


def _reverse_wall(path, mapped, position_epsilon):
    if (path.role != 'wall' or path.arc is not None or path.front is not None
            or any(np.any(np.linalg.norm(np.diff(array, axis=0), axis=1) <= position_epsilon)
                   for array in (path.points, mapped.source_points, mapped.points))):
        raise ValueError('This reversal diagnostic requires a generated wall with resolved straight edges')
    widths = None if path.widths is None else path.widths[::-1].copy()
    extrusion = None if path.extrusion is None else np.r_[0., path.extrusion[:0:-1]]
    path = replace(path, points=path.points[::-1].copy(), widths=widths, extrusion=extrusion)
    scales = None if mapped.thickness_scales is None else mapped.thickness_scales[::-1].copy()
    mapped = replace(mapped, points=mapped.points[::-1].copy(), normals=mapped.normals[::-1].copy(),
                     source_points=mapped.source_points[::-1].copy(), volume_scales=mapped.volume_scales[::-1].copy(),
                     thickness_scales=scales)
    return path, mapped


def _wall_spans(path, mapped, split, position_epsilon, *, reverse_first=True):
    (vertex,) = np.flatnonzero(np.all(mapped.source_points == path.points[split], axis=1))

    def span(first, last, a, b):
        widths = None if path.widths is None else path.widths[first:last]
        extrusion = None if path.extrusion is None else np.r_[0., path.extrusion[first+1:last+1]]
        source = replace(path, points=path.points[first:last+1], widths=widths, extrusion=extrusion)
        section = slice(a, b+1)
        heights = None if mapped.thickness_scales is None else mapped.thickness_scales[section]
        inverse = replace(mapped, points=mapped.points[section], normals=mapped.normals[section],
                          source_points=mapped.source_points[section], volume_scales=mapped.volume_scales[section],
                          thickness_scales=heights)
        return source, inverse

    first = span(0, split, 0, vertex)
    second = span(split, len(path.points)-1, vertex, len(mapped.points)-1)
    return [_reverse_wall(*first, position_epsilon) if reverse_first else first, second]


def replay(engine, journal, output, boundary, contour, archive, seam=None, reverse=False, split=None,
           second_first=False, search_options=None):
    sys.path.insert(0, str(engine.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.audit import Audit, PlanningError, json_value
    from sn_slicer.chunks import decompose
    from sn_slicer.config import Settings
    from sn_slicer.math3d import PATH_POSITION_EPSILON
    from sn_slicer.performance import Performance, _active
    from sn_slicer.path_arrival import closed_wall_starts
    from sn_slicer.planner import Planner
    from sn_slicer.preparation import read_paths
    from sn_slicer.recovery import load_saved_slice

    saved = load_saved_slice(journal)
    if search_options:
        search_keys = {'fast_slicing', 'ik_seeds', 'route_samples', 'segment_time_limit', 'segment_work_limit'}
        if not search_options.keys() <= search_keys:
            raise ValueError('Only search settings may change in this matched diagnostic')
        saved.settings = Settings.model_validate({**saved.settings.model_dump(), **search_options})
    resume = saved.at(boundary)
    if len(resume.instructions) != boundary or resume.checkpoint.get('edge_position') is not None:
        raise ValueError('Choose a verified whole-contour boundary')
    output.mkdir(parents=True, exist_ok=False)
    audit = Audit(saved.settings, output)
    planner = Planner(saved.document, saved.machine, saved.settings, audit, resume.component_meshes)
    profile = Performance(audit.directory, audit.performance_context)
    token = _active.set(profile)
    error = None
    completed = False
    try:
        chunks = decompose(saved.document.mesh, saved.settings, audit)
        chunk = next(chunk for chunk in chunks if chunk.id == archive.stem)
        planner._restore_prefix(resume)
        planner._context.update(chunk=chunk.id)
        path, mapped = next(islice(read_paths(archive), contour, contour+1))
        if seam is not None:
            path, mapped = next((candidate, values) for index, candidate, values in closed_wall_starts(path, mapped)
                                if index == seam)
        candidates = [_reverse_wall(path, mapped, PATH_POSITION_EPSILON) if reverse else (path, mapped)]
        if split is not None:
            candidates = _wall_spans(path, mapped, split, PATH_POSITION_EPSILON)
            if second_first:
                candidates.reverse()
        area = np.pi*(saved.machine.filament_diameter/2)**2
        with audit.scope(chunk=chunk.id, layer=path.layer, contour=contour, evaluation='toolpath'):
            for candidate, values in candidates:
                if not planner._plan_path(chunk, candidate, values, area, contour):
                    break
            else:
                completed = True
        profile.status = 'complete'
    except PlanningError as exc:
        error = {'code': exc.code, 'message': str(exc), 'details': exc.details}
        profile.status = 'failed'
    finally:
        additions = planner.plan.instructions[boundary:]
        report = {'revision': ALGORITHM_REVISION, 'boundary': boundary, 'contour': contour,
                  'seam': seam, 'reverse': reverse, 'split': split, 'second_first': second_first,
                  'search_options': search_options,
                  'complete_path': completed, 'source_sha256': saved.document.digest,
                  'beads': len(planner.support.beads), 'spheres': len(planner.world.centers),
                  'extrusion_mm': sum(cmd.extrusion for cmd in additions if cmd.kind == 'extrude'),
                  'new_commands': [asdict(cmd) for cmd in additions], 'failure': error}
        (output / 'result.json').write_text(json.dumps(json_value(report), indent=2), encoding='utf-8')
        _active.reset(token)
        profile.write()
        planner.kinematics.close_numeric_workers()
        audit.close()
    return 1 if error else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('engine', 'journal', 'output', 'archive'):
        parser.add_argument(option, type=Path)
    parser.add_argument('--boundary', type=int, required=True)
    parser.add_argument('--contour', type=int, required=True)
    parser.add_argument('--seam', type=int)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--split', type=int)
    parser.add_argument('--second-first', action='store_true')
    parser.add_argument('--search-options', type=Path)
    opts = parser.parse_args()
    settings = json.loads(opts.search_options.read_text(encoding='utf-8')) if opts.search_options else None
    raise SystemExit(replay(opts.engine, opts.journal, opts.output, opts.boundary, opts.contour, opts.archive,
                            opts.seam, opts.reverse, opts.split, opts.second_first, settings))
