"""Measure directional endpoint access at verified chronological prefixes.

A negative sample says nothing about other directions or about global feasibility.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from sn_slicer.audit import Audit
from sn_slicer.deposition_routes import TargetRouteSpace
from sn_slicer.math3d import unit
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    saved = load_saved_slice(args.session)
    last = saved.retry()
    state = last.path_state
    i = state['ends'][last.checkpoint['edge_position']]
    start, end = np.asarray(state['points'][i-1:i+1])
    mid = (start+end)/2
    normal = np.asarray(state['normals'][i])
    space = TargetRouteSpace.at(mid, normal, unit(end-start))
    checkpoints = [c for c in saved.checkpoints if c.get('chunk') == last.checkpoint['chunk']
                   and c.get('edge_position') is not None]
    poses = {}
    reference_q = np.asarray(last.instructions[-1].joints)
    for cp in checkpoints:
        resume = saved.at(cp['instructions'])
        if resume.verification_prefix is not None or not resume.material_pages:
            continue
        audit = Audit(saved.settings, directory=args.output)
        try:
            planner = Planner(saved.document,saved.machine,saved.settings,audit,saved.component_meshes)
            planner._restore_prefix(resume)
            if not poses:
                # Use the same kinematic witnesses against every prefix.
                for tilt in (65,70,75,80,85,90):
                    for azimuth in range(0,360,10):
                        direction, heading = space.frame(np.radians(tilt), np.radians(azimuth))
                        candidates = planner.kinematics.generic_ik.upright_arrival_candidates(
                            mid,direction,heading,reference_q,planner.settings,audit,rotary=False)
                        poses[tilt,azimuth] = [c.pose.q.copy() for c in candidates]
            observations = {}
            for (tilt,azimuth), joints in poses.items():
                hits = observations.setdefault(tilt,[])
                if any(planner.world.check_pose(planner.kinematics.forward(q),mid).clear for q in joints):
                    hits.append(azimuth)
            print(json.dumps(dict(instructions=len(resume.instructions),beads=len(planner.support.beads),
                                  contour=cp['contour'],kinematic_poses=sum(map(len,poses.values())),clear_azimuths=observations)),flush=True)
        finally:
            audit.close()


if __name__ == '__main__':
    main()
