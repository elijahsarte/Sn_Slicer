"""Inspect a fresh failed straight stroke at its indexed chronological boundary.

Run with python -m tools.Examples.probe_straight_edge_v209 SESSION --output DIR.
Reports necessary contact, machine and sweep checks. Does not commit a stroke.
"""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np

from sn_slicer.audit import Audit
from sn_slicer.coherent_wall import profiled_directions
from sn_slicer.math3d import unit
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice


def probe(planner, points, normal):
    kin = planner.kinematics
    start, end = points
    tangent = unit(end-start)
    counts = Counter()
    seen = set()
    witnesses = {}
    for direction, heading in profiled_directions(planner, start, normal, tangent):
        counts['directions'] += 1
        for candidate in kin.generic_ik.upright_arrival_candidates(
                start, direction, heading, planner.q, planner.settings, planner.audit, rotary=False):
            q = candidate.pose.q
            if q.tobytes() in seen:
                continue
            seen.add(q.tobytes())
            up = candidate.pose.frames[planner.machine.bed][:3,:3].T @ candidate.pose.up
            dest = kin.generic_ik.affine_continuation(end, up, tangent, q, planner.settings)
            a = planner.world.check_pose(candidate.pose, start)
            b = planner.world.check_pose(dest.pose, end) if dest else None
            key = ('start_clear' if a.clear else str(a.pair)) + ' / ' + (
                'end_ik' if b is None else 'end_clear' if b.clear else str(b.pair))
            if a.clear and b and b.clear:
                sweep = planner.world.sweep(q, dest.pose.q, points)
                key += ' / ' + ('sweep_clear' if sweep.clear else str(sweep.pair))
            if dest and (a.clear or b.clear):
                mid = (start+end)/2
                middle = kin.generic_ik.affine_continuation(mid,up,tangent,q,planner.settings)
                if middle and planner.world.check_pose(middle.pose,mid).clear:
                    key += ' / mid_clear'
                    first, last = ((candidate,middle) if a.clear else (middle,dest))
                    segment = np.array([start,mid] if a.clear else [mid,end])
                    if planner.world.sweep(first.pose.q,last.pose.q,segment).clear:
                        key += ' / half_clear'
            counts[key] += 1
            witnesses.setdefault(key, dict(q=q.tolist(), up=up.tolist()))
    return dict(counts=counts, witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    saved = load_saved_slice(args.session)
    resume = saved.retry()
    state = resume.path_state
    cp = resume.checkpoint
    if not state or 'edge_position' not in cp or resume.verification_prefix is not None:
        raise ValueError('Need exact indexed source-edge boundary')
    i = state['ends'][cp['edge_position']]
    points = np.asarray(state['points'][i-1:i+1])
    normal = np.asarray(state['normals'][i])
    audit = Audit(saved.settings, directory=args.output)
    try:
        p = Planner(saved.document,saved.machine,saved.settings,audit,saved.component_meshes)
        p._restore_prefix(resume)
        report = dict(source=saved.document.digest, contour=cp['contour'], chunk=cp['chunk'],
                      instructions=len(p.plan.instructions), beads=len(p.support.beads),
                      q=p.q.tolist(), points=points.tolist(), normal=normal.tolist())
        print(json.dumps(report),flush=True)
        report.update(probe(p,points,normal))
        (audit.directory/'probe.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report['counts']))
    finally:
        audit.close()


if __name__ == '__main__':
    main()
