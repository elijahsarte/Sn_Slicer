"""Investigate supported tool directions and machine postures on a recorded edge."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc


def probe(engine, journal, failure, directions, output):
    sys.path.insert(0, str(engine.resolve()))
    from sn_slicer.audit import Audit, json_value
    from sn_slicer.instruction_shortcuts import ProofAudit
    from sn_slicer.math3d import angle
    from sn_slicer.planner import Planner
    from sn_slicer.quality import candidate_quality, deposition_height
    from sn_slicer.recovery import load_saved_slice

    edge = json.loads(failure.read_text(encoding='utf-8'))
    saved = load_saved_slice(journal)
    resume = saved.at(edge['edge_boundary'])
    output.mkdir(exist_ok=False, parents=True)
    audit = Audit(saved.settings.model_copy(update={'record_state': False}), output)
    planner = Planner(saved.document, saved.machine, audit.settings, audit, resume.component_meshes)
    quiet = ProofAudit(audit)
    counts, passes = Counter(), []
    seen = set()
    start, target, normal, tangent = (np.asarray(edge['segment'][name]) for name in ('start','end','normal','tangent'))
    points = np.linspace(start, target, 5)
    settings, kin, world, material = planner.settings, planner.kinematics, planner.world, planner.support
    planner._restore_prefix(resume)
    state = resume.path_state
    heights = np.asarray(state['physical_heights'])
    first = int(state['ends'][resume.checkpoint['edge_position']])
    planner._layer_thickness = float(heights if heights.ndim == 0 else (heights[first-1]+heights[first])*.5)
    previous = kin.forward(planner.q)
    current_up = previous.frames[planner.machine.bed][:3, :3].T@previous.up
    current = planner.q.copy()

    def inspect(choice, family):
        pose = choice.pose
        key = family, pose.q.tobytes()
        if key in seen:
            return
        seen.add(key)
        counts[family+'.tested'] += 1
        probe_up = pose.frames[planner.machine.bed][:3, :3].T@pose.up
        error = angle(probe_up, normal)
        thickness = deposition_height(planner._layer_thickness, error)
        if not material.contacts(points, np.broadcast_to(probe_up, points.shape), thickness).all():
            counts[family+'.whole_edge_contact_decline'] += 1
        result = world.check_pose(pose, target)
        if not result.clear:
            counts[family+'.endpoint.'+'/'.join(result.pair)] += 1
            return
        counts[family+'.endpoint.clear'] += 1
        if planner._candidate_direct_interpolation_ok(choice, target) and world.sweep(current, pose.q, [start, target]).clear:
            counts[family+'.direct_sweep'] += 1
        entry = kin.generic_ik.affine_continuation(start, probe_up, tangent, pose.q, settings)
        if entry is None:
            return
        if not world.check_pose(entry.pose, start).clear:
            counts[family+'.held_start.collision'] += 1
            return
        if not world.sweep(entry.pose.q, pose.q, [start, target]).clear:
            counts[family+'.held_sweep.collision'] += 1
            return
        counts[family+'.held_sweep.clear'] += 1
        if material.contacts(points, np.broadcast_to(probe_up, points.shape), thickness).all():
            candidate = replace(choice, orientation_error=error)
            passes.append({'family': family, 'q_start': entry.pose.q, 'q_end': pose.q,
                           'up': probe_up, 'score': candidate_quality(candidate), 'bead_height': thickness})

    try:
        # Examine supported directions both near the accepted posture and
        # close to the original contour normal, before independent joint seeds.
        valid = [row for row in json.loads(directions.read_text()) if row['clear']]
        near = sorted(valid, key=lambda row: -np.dot(row['direction'], current_up))[:24]
        aligned = sorted(valid, key=lambda row: -np.dot(row['direction'], normal))[:32]
        by_index = {row['index']: row for row in near+aligned+valid[::7]}
        broad = settings.model_copy(update={'ik_seeds': 16})
        for row in by_index.values():
            up = np.asarray(row['direction'])
            for c in kin.solve(target, up, tangent, current, broad, quiet, broad=True, force_numeric=True):
                inspect(c, 'contact_ik')
        active = set(kin.generic_ik.active_indices(False))
        varying = [i for i in range(len(kin.minimum)) if kin.maximum[i] > kin.minimum[i]
                   and (i not in kin.generic_ik.affine_translation_axes or i not in active)]
        samples = qmc.Sobol(len(varying), scramble=True, seed=0).random_base2(10)
        for radius in (.12, .35, 1.):
            for row in samples:
                q = np.clip(current.copy(), kin.minimum, kin.maximum)
                q[varying] = np.clip(q[varying]+(2*row-1)*(kin.maximum-kin.minimum)[varying]*radius,
                                     kin.minimum[varying], kin.maximum[varying])
                frame = kin.forward(q)
                up = frame.frames[planner.machine.bed][:3,:3].T @ frame.up
                solution = kin.generic_ik.affine_continuation(target, up, tangent, q, settings)
                if solution is not None:
                    inspect(solution, 'joint_posture')
            report = {'candidates': counts, 'held_edge_witnesses': sorted(passes, key=lambda row: row['score']),
                      'radius_complete': radius, 'source_sha256': saved.document.digest,
                      'native_chronological_beads': len(material.beads), 'spheres': len(world.centers)}
            (output/'result.json').write_text(json.dumps(json_value(report), indent=2)+'\n', encoding='utf-8')
    finally:
        kin.close_numeric_workers()
        audit.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('engine', 'journal', 'failure', 'directions', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.engine, args.journal, args.failure, args.directions, args.output)
