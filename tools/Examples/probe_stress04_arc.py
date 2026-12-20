"""Replay one real failed arc from a local journal. Stop at its next checkpoint."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from sn_slicer.algorithm import ALGORITHM_REVISION
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.planner import Planner
from sn_slicer.performance import profile_run
from sn_slicer.recovery import load_saved_slice


class EdgeComplete(Exception):
    pass


@profile_run
def replay(planner, chunk, resume, contour):
    try:
        planner._continue_saved_edges(chunk, resume, contour)
    except EdgeComplete:
        return
    raise AssertionError('No boundary callback')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--segment-seconds', type=float,
                        help='Local timing comparison only. Otherwise retain the journal deadline.')
    args = parser.parse_args()
    saved = load_saved_slice(args.journal)
    resume = saved.failed_edge_retry()
    if not resume or not resume.path_state.get('curve'):
        raise ValueError('Expected a confirmed unfinished circular edge')
    args.output.mkdir(parents=True, exist_ok=True)
    settings = saved.settings.model_copy(update={'visual_enabled': False})
    if args.segment_seconds is not None:
        settings = type(settings).model_validate({**settings.model_dump(),
                                                  'segment_time_limit': args.segment_seconds})
    audit = Audit(settings, args.output, background=True)
    try:
        p = Planner(saved.document, saved.machine, settings, audit, saved.component_meshes)
        context = saved.terminal_result['data']['context']
        # The chunk supplies the saved frame only. This is a local suffix
        # replay with the actual deposited material, not a geometry rerun.
        chunk = SimpleNamespace(id=context['chunk'], to_part=np.asarray(context['chunk_frame']))
        p._context.update(chunk=chunk.id)
        p._restore_prefix(resume)
        if not p.world.has_material_geometry():
            raise ValueError('Material prefix missing')
        boundary = len(p.plan.instructions)
        position = resume.checkpoint['edge_position']
        state = resume.path_state
        i = state['ends'][position]
        expected = state['amounts'][i-1]

        def stop(state_id, next_position):
            assert state_id == state['id'] and next_position == position+1
            raise EdgeComplete

        p._save_edge_boundary = stop
        start = time.monotonic()
        cpu = time.process_time()
        result = {'revision': ALGORITHM_REVISION, 'prefix': boundary, 'expected': expected,
                  'original_limit': saved.settings.segment_time_limit,
                  'trial_limit': settings.segment_time_limit}
        try:
            replay(p, chunk, resume, context['contour'])
            result['status'] = 'edge_complete'
        except PlanningError as exc:
            result['status'] = exc.code
        suffix = p.plan.instructions[boundary:]
        amount = sum(c.extrusion for c in suffix if c.kind == 'extrude')
        result.update(wall=time.monotonic()-start, cpu=time.process_time()-cpu,
                      commands=len(suffix), actual=amount, modes=[c.mode for c in suffix])
        if result['status'] == 'edge_complete':
            np.testing.assert_allclose(suffix[-1].point, state['points'][i], atol=1e-10, rtol=0)
            assert abs(amount-expected) <= .05*expected
        from dataclasses import asdict
        (audit.directory / 'suffix.json').write_text(json.dumps([asdict(c) for c in suffix]))
        print(json.dumps(result), flush=True)
    finally:
        audit.close()


if __name__ == '__main__':
    main()
