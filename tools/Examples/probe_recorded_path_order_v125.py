"""Route a certified archive with promoted paths and full native physical checks."""

import argparse
from collections import Counter
import hashlib
from itertools import chain, islice
import json
from pathlib import Path
import sys

import numpy as np


def _section_spans(path, mapped, intervals, position_epsilon):
    """Split at exact archive vertices and classify each unchanged edge interval."""
    from probe_recorded_deposition_v119 import _wall_spans

    end = len(path.points)-1
    limits = sorted({0, end, *(x for pair in intervals for x in pair)})
    if any(not 0 <= a < b <= end for a, b in intervals):
        raise ValueError('Every early interval must cover existing source edges')
    early, deferred = [], []
    for a, b in zip(limits, limits[1:]):
        if b != end:
            span, (path, mapped) = _wall_spans(path, mapped, b-a, position_epsilon, reverse_first=False)
        else:
            span = path, mapped
        queue = early if any(start <= a and b <= stop for start, stop in intervals) else deferred
        queue.append(span)
    return early, deferred


def run(args):
    if len(set(args.move)) != len(args.move):
        raise ValueError('A source path may only be promoted once')
    if args.before < 0 or min(args.move) < 0:
        raise ValueError('Archive path indices must be nonnegative')
    intervals = [(0, args.front_edges)] if args.front_edges is not None else args.early_span
    if intervals and len(args.move) != 1:
        raise ValueError('Promoting spans requires one source path')
    if intervals and args.before > args.move[0]:
        raise ValueError('An early span must precede its original source path')
    sys.path.insert(0, str(args.engine.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.audit import Audit, PlanningError, json_value
    from sn_slicer.chunks import decompose
    from sn_slicer.math3d import PATH_POSITION_EPSILON
    from sn_slicer.path_arrival import closed_wall_starts
    from sn_slicer.performance import Performance, _active
    from sn_slicer.planner import Planner
    from sn_slicer.preparation import read_paths
    from sn_slicer.recovery import load_saved_slice

    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    saved = load_saved_slice(args.journal)
    resume = saved.at(args.boundary)
    if len(resume.instructions) != args.boundary or resume.checkpoint.get('edge_position') is not None:
        raise ValueError('The trial requires a whole-contour start')
    args.output.mkdir(parents=True, exist_ok=False)
    audit = Audit(saved.settings, args.output)
    profile = Performance(audit.directory, audit.performance_context)
    audit.performance = profile
    token = _active.set(profile)
    planner = Planner(saved.document, saved.machine, saved.settings, audit, resume.component_meshes)
    outcome = {'revision': ALGORITHM_REVISION, 'source_sha256': saved.document.digest,
               'journal_sha256': digest(args.journal), 'prepared_sha256': digest(args.archive),
               'engine_manifest_sha256': digest(args.engine/'manifest.json'), 'args': sys.argv[1:],
               'boundary': args.boundary, 'priority_indices': args.move, 'before': args.before,
               'early_source_edges': args.front_edges, 'early_intervals': intervals,
               'seams': args.seam, 'reversed_paths': args.reverse_path,
               'completed': [], 'complete_chunk': False}
    try:
        chunk = next(chunk for chunk in decompose(saved.document.mesh, saved.settings, audit)
                     if chunk.id == args.archive.stem)
        planner._restore_prefix(resume)
        planner._context.update(chunk=chunk.id)
        area = np.pi*(saved.machine.filament_diameter/2)**2
        stream = enumerate(read_paths(args.archive))
        last = max(args.before, *args.move)
        first = list(islice(stream, last+1))
        if len(first) <= last:
            raise ValueError('The archived path index is out of range')
        moved = [first[i] for i in args.move]
        if intervals:
            only, (path, mapped) = moved[0]
            early, deferred = _section_spans(path, mapped, intervals, PATH_POSITION_EPSILON)
            moved = [(only, item) for item in early]
            remaining = ((i, span) for i, item in first[args.before:]
                         for span in (deferred if i == only else (item,)))
        else:
            remaining = (item for item in first[args.before:] if item[0] not in args.move)
        lead = (item for item in first[:args.before] if item[0] not in args.move)
        trial = chain(lead, moved, remaining, stream)
        seams = dict(args.seam)
        for step, (path_index, (path, mapped)) in enumerate(trial):
            if args.limit is not None and step == args.limit:
                break
            outcome['active_path'] = path_index
            if path_index in seams:
                choices = closed_wall_starts(path, mapped)
                path, mapped = next((candidate, inverse) for index, candidate, inverse in choices
                                    if index == seams[path_index])
            if path_index in args.reverse_path:
                from probe_recorded_deposition_v119 import _reverse_wall
                path, mapped = _reverse_wall(path, mapped, PATH_POSITION_EPSILON)
            initial = len(planner.plan.instructions)
            with audit.scope(chunk=chunk.id, layer=path.layer, contour=path_index, evaluation='toolpath'):
                if not planner._plan_path(chunk, path, mapped, area, path_index):
                    break
            deposit = sum(c.extrusion for c in planner.plan.instructions[initial:] if c.kind == 'extrude')
            outcome['completed'].append({'contour': path_index, 'layer': path.layer,
                                         'commands': len(planner.plan.instructions), 'filament_mm': deposit})
        else:
            outcome['complete_chunk'] = True
        profile.status = 'complete'
    except PlanningError as exc:
        outcome['failure'] = {'code': exc.code, 'message': str(exc), 'details': exc.details}
        profile.status = 'failed'
    finally:
        added = planner.plan.instructions[args.boundary:]
        outcome['added'] = dict(Counter(c.kind for c in added))
        outcome['filament_mm'] = sum(c.extrusion for c in added if c.kind == 'extrude')
        (args.output/'result.json').write_text(json.dumps(json_value(outcome), indent=2)+'\n', encoding='utf-8')
        _active.reset(token)
        profile.write()
        planner.kinematics.close_numeric_workers()
        audit.close()
    return int('failure' in outcome)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('engine', 'journal', 'archive', 'output'):
        parser.add_argument(name, type=Path)
    for name in ('boundary', 'before'):
        parser.add_argument('--'+name, type=int, required=True)
    parser.add_argument('--move', type=int, required=True, action='append')
    parser.add_argument('--front-edges', type=int)
    parser.add_argument('--early-span', nargs=2, type=int, action='append')
    parser.add_argument('--seam', nargs=2, type=int, action='append', default=[])
    parser.add_argument('--reverse-path', type=int, action='append', default=[])
    parser.add_argument('--limit', type=int)
    raise SystemExit(run(parser.parse_args()))
