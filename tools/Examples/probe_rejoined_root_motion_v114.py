"""Route a ready branch archive against the Stress 03 journal's real material."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np


def main(engine, journal, archive, output, paths):
    sys.path.insert(0, str(engine.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.attachment_partition import rejoining_attachment_layout
    from sn_slicer.audit import Audit, PlanningError, json_value
    from sn_slicer.chunks import decompose
    from sn_slicer.math3d import transform_points
    from sn_slicer.performance import Performance, _active
    from sn_slicer.planner import Planner
    from sn_slicer.preparation import read_paths
    from sn_slicer.recovery import load_saved_slice
    from itertools import islice

    saved = load_saved_slice(journal)
    if saved.document.digest != '4082f040d6c6bc5c15afb166114bf241f663c51ec695491502542d5882288953':
        raise ValueError('The journal does not contain the target model')
    resume = saved.at()
    if len(resume.instructions) != 15275:
        raise ValueError('The journal does not contain the intended committed prefix')
    output.mkdir(parents=True, exist_ok=False)
    audit = Audit(saved.settings, output)
    planner = Planner(saved.document, saved.machine, saved.settings, audit, resume.component_meshes)
    profile = Performance(audit.directory, audit.performance_context)
    token = _active.set(profile)
    failure = None
    planned = []
    try:
        chunks = decompose(saved.document.mesh, saved.settings, audit)
        branch = chunks[1]
        _, transform = rejoining_attachment_layout(branch, saved.settings, 1e-6, audit)[0]
        planner._restore_prefix(resume)
        area = np.pi*(saved.machine.filament_diameter/2)**2
        planner._context['chunk'] = branch.id
        first_layer = None
        for i, (path, mapped) in enumerate(islice(read_paths(archive), paths)):
            if first_layer is None:
                first_layer = path.layer
            path = replace(path, layer=path.layer-first_layer, front=None)
            mapped = replace(mapped, points=transform_points(transform, mapped.points),
                             normals=mapped.normals@transform[:3, :3].T)
            planner._contour_fallback = False
            with audit.scope(chunk=branch.id, layer=path.layer, contour=i, evaluation='toolpath'):
                if planner._plan_path(branch, path, mapped, area, i):
                    planned.append(i)
        profile.status = 'complete'
    except PlanningError as exc:
        failure = {'code': exc.code, 'message': str(exc), 'details': exc.details}
        profile.status = 'failed'
    finally:
        added = planner.plan.instructions[len(resume.instructions):]
        report = {'revision': ALGORITHM_REVISION, 'recorded_commands': len(resume.instructions),
                  'source_sha256': saved.document.digest, 'archive': str(archive.resolve()),
                  'first_root_only': True, 'accepted_path_indices': planned,
                  'extrusion_mm': sum(command.extrusion for command in added if command.kind == 'extrude'),
                  'new_commands': [asdict(command) for command in added], 'failure': failure}
        (output / 'result.json').write_text(json.dumps(json_value(report), indent=2), encoding='utf-8')
        _active.reset(token)
        profile.write()
        planner.kinematics.close_numeric_workers()
        audit.close()
    return 1 if failure else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('journal', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--paths', type=int, default=8)
    args = parser.parse_args()
    raise SystemExit(main(args.engine, args.journal, args.archive, args.output, args.paths))
