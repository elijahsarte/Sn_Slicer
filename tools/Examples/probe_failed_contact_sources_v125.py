"""Attribute recorded endpoint rejections to earlier chronological material."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def run(args):
    sys.path.insert(0, str(args.engine.resolve()))
    from sn_slicer.audit import Audit
    from sn_slicer.math3d import angle, transform_points
    from sn_slicer.planner import Planner
    from sn_slicer.quality import deposition_height
    from sn_slicer.recovery import load_saved_slice
    from sn_slicer.snapshot import StateReader

    reference = json.loads(args.failure.read_text(encoding='utf-8'))
    target = reference['segment']['end']
    saved = load_saved_slice(args.journal)
    reader = StateReader(args.journal)
    try:
        proposals = {}
        rows = reader.db.execute("SELECT sequence FROM events WHERE stage='deposition_endpoint_rejected' "
                                 "ORDER BY sequence DESC LIMIT 400")
        for (sequence,) in rows:
            event = reader.event(sequence, arrays=False)
            row = event['data']
            if event['context'].get('contour') == reference['context']['contour'] and row.get('point') == target:
                proposals[tuple(row['q'])] = row.get('pair', [])
    finally:
        reader.db.close()
    if not proposals:
        raise ValueError('The journal contains no recorded endpoint proposals for that contour and target')

    args.output.mkdir(parents=True, exist_ok=False)
    output = {'source_sha256': saved.document.digest, 'point': target, 'proposals': len(proposals),
              'boundaries': {}, 'changed': []}
    configurations = {}
    latest = reference['edge_boundary']
    tip_state = saved.at(latest)
    height_array = np.asarray(tip_state.path_state['physical_heights'])
    first = int(tip_state.path_state['ends'][tip_state.checkpoint['edge_position']])
    height = float(height_array if height_array.ndim == 0 else (height_array[first-1]+height_array[first])*.5)
    bound = {args.earlier, latest}
    if args.all_contours:
        for count, checkpoint, _ in saved._checkpoint_index[1]:
            if args.earlier < count < latest and checkpoint.get('edge_position') is None:
                bound.add(count)
    for boundary in sorted(bound):
        resume = saved.at(boundary)
        if len(resume.instructions) != boundary:
            raise ValueError('Use only a verified checkpoint for the independent comparison')
        audit = Audit(saved.settings.model_copy(update={'record_state': False}), args.output/str(boundary))
        try:
            planner = Planner(saved.document, saved.machine, audit.settings, audit, resume.component_meshes)
            planner._restore_prefix(resume)
            reactions = {}
            supported = Counter()
            for joints in proposals:
                pose = planner.kinematics.forward(np.asarray(joints))
                collision = planner.world.check_pose(pose, np.asarray(target))
                result = 'clear' if collision.clear else '/'.join(collision.pair)
                reactions[joints] = result
                matrix = np.linalg.inv(pose.frames[saved.machine.bed])
                actual = transform_points(matrix, pose.tip)
                up = matrix[:3, :3] @ pose.up
                bead_height = deposition_height(height, angle(up, reference['segment']['normal']))
                if planner.support.contacts(np.array([actual]), np.array([up]), bead_height)[0]:
                    supported[result] += 1
            configurations[boundary] = reactions
            output['boundaries'][boundary] = {'beads': len(planner.support.beads), 'spheres': len(planner.world.centers),
                                               'chunk': resume.checkpoint.get('chunk'), 'contour': resume.checkpoint.get('contour'),
                                               'outcomes': Counter(reactions.values()), 'supported_endpoints': supported}
        finally:
            audit.close()
    first, last = configurations[args.earlier], configurations[latest]
    output['changed'] = [{'q': q, 'earlier': first[q], 'later': last[q]} for q in first if first[q] != last[q]]
    (args.output/'result.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('engine', 'journal', 'failure', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--earlier', type=int, required=True)
    parser.add_argument('--all-contours', action='store_true')
    run(parser.parse_args())
