"""Record-accurate sequence navigation and explainable solver snapshots.

This module deliberately has no Qt/PyVista imports: navigation and mathematics
can be tested without a GPU. Tweening joint states is labeled *illustrative*
and must never be presented as a recorded optimizer evaluation.
"""
from __future__ import annotations

import numpy as np
from functools import lru_cache
import json
from pathlib import Path


def adjacent_evaluation(db, sequence, direction, after, until):
    """Return the actual adjacent logged event, not a sparsely sampled keyframe."""
    if direction not in (-1, 1):
        raise ValueError('direction must be -1 or 1')
    comparison, ordering = ('>', 'ASC') if direction > 0 else ('<', 'DESC')
    row = db.execute(
        f'SELECT sequence FROM events WHERE sequence {comparison} ? '
        f'AND sequence>? AND sequence<=? ORDER BY sequence {ordering} LIMIT 1',
        (int(sequence), int(after), int(until))).fetchone()
    return int(row[0]) if row else None


def recorded_joint_state(event, joint_count):
    m = event.get('math') or {}
    if not isinstance(m, dict):
        return None
    q = m.get('q')
    if q is None:
        q = m.get('q_end')
    if q is None:
        q = m.get('arrival_joints')
    try:
        v = np.asarray(q, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return None
    if v.shape != (joint_count,) or not np.isfinite(v).all():
        return None
    return v


def solver_breakdown(event):
    """Explain recorded IK residual, with truthful values and units."""
    m = event.get('math') or {}
    if not isinstance(m, dict) or event.get('stage') != 'ik_iteration':
        return None
    result = {'terms': [], 'notes': []}
    target, tip, target_up, tool_up = (m.get(k) for k in ('target', 'TCP', 'target_up', 'tool_up'))
    try:
        if target is not None and tip is not None:
            error = np.asarray(tip, float) - np.asarray(target, float)
            if error.shape == (3,) and np.isfinite(error).all():
                result['terms'].append(('TCP position', '10 × (TCP_world − target_world)',
                                        error.tolist(), (10*error).tolist(), float(np.dot(10*error, 10*error))))
        if target_up is not None and tool_up is not None:
            error = np.asarray(tool_up, float)-np.asarray(target_up, float)
            if error.shape == (3,) and np.isfinite(error).all():
                result['terms'].append(('Tool orientation', '10 × (tool_up − target_up)',
                                        error.tolist(), (10*error).tolist(), float(np.dot(10*error, 10*error))))
        residual = np.asarray(m.get('residual'), dtype=float)
        if residual.ndim == 1 and residual.size and np.isfinite(residual).all():
            result['objective'] = float(np.dot(residual, residual))
            result['residual_norm'] = float(np.linalg.norm(residual))
            result['residual_length'] = int(residual.size)
    except (ValueError, TypeError, OverflowError):
        pass
    result['notes'].append('SciPy minimizes ½ Σ rᵢ(q)² inside joint limits. Every logged q is one real function evaluation, including finite-difference probes; it is NOT necessarily an accepted step.')
    result['notes'].append('Part-space target and surface normal are transformed by the current bed pose before comparison with the world-space nozzle tip and tool orientation.')
    return result


def animated_joints(a, b, fraction):
    """An illustrative transition between two logged joint vectors, not solver data."""
    t = float(np.clip(fraction, 0., 1.))
    t = t*t*(3.-2.*t)  # smooth-step camera presentation only
    return np.asarray(a, float)*(1-t)+np.asarray(b, float)*t


@lru_cache(maxsize=1)
def operation_reference():
    """Plain-language descriptions for every statically emitted stage."""
    try:
        path=Path(__file__).with_name('operation_descriptions.json')
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        return {}


def stage_story(event):
    """Visual teaching caption keyed by actual stage; future stages get safe fallback."""
    stage = event.get('stage', 'unknown')
    stories = {
        'ik_iteration': ('Find a reachable nozzle pose', 'The solver proposes a complete joint vector q. Forward kinematics places the bed and tool. The world-space nozzle tip and direction are compared against the requested tip and normal. Their weighted differences are minimized subject to joint limits.'),
        'ik_candidate': ('Accept or reject a candidate pose', 'The found joint configuration is tested against the allowed position, orientation, and tangent errors. A small residual alone does not prove the pose is safe or reachable.'),
        'deferred_subdivision': ('Split an unprintable segment', 'The unprintable source edge A→B is divided into A→M and M→B. Each new edge is planned independently, with half of the original extrusion assigned to each child.'),
        'segment_begin': ('Set a desired deposition segment', 'The source geometry requests an extrusion from A to B with a specified surface normal. No machine movement has been accepted yet.'),
        'interpolation': ('Check motion between two poses', 'Even reachable endpoints can be connected by an unsafe or inaccurate joint path. Sample q(t), transform the nozzle into the part frame, and measure the gap from the intended source segment.'),
        'collision_sample': ('Test an intermediate machine pose', 'Move the virtual machine to a sampled joint configuration, transform solid components, and check for forbidden overlaps. A logged pair is a result, not the full contact geometry.'),
        'collision': ('Check solid-body clearance', 'Compare transformed nozzle, carriage, bed, and other physical components. Rejected collisions must not become printer instructions.'),
        'inverse_map': ('Map a curved-field point back to the part', 'Find the containing field cell, its barycentric weights and the corresponding undeformed position. Interpolate the mapped coordinates and normals in the original part.'),
        'rotation_field': ('Build smooth preferred directions', 'Compute a spatially varying orientation field used to orient curved deposition. The field guides paths, rather than issuing printer motion by itself.'),
        'classify': ('Choose a type of deposition', 'Measure path curvature and normal variation, then decide whether a conventional path or a rotation-following path is appropriate.'),
        'instruction': ('Commit a machine command', 'The accepted endpoint joint vector, tool-tip target, deposited filament and duration become an executable instruction.'),
        'failure': ('Explain why planning stopped', 'The recorded stage, context and preceding evaluations show which attempt failed. The last solver sample is not necessarily the root cause.'),
    }
    record=operation_reference().get(stage)
    if stage in stories:
        title, explanation=stories[stage]
        if record is not None:
            explanation+='\n\nIn plain language: '+record['summary']
    elif record is not None:
        title, explanation=stage.replace('_',' ').capitalize(),record['summary']
    else:
        title, explanation=stage.replace('_',' ').capitalize(),(
            'Inspect the recorded inputs, mathematical values and decisions below. '
            'The renderer does not invent geometry or intermediate steps that were not saved.')
    return title, explanation


def measured_one_axis_difference(before, after, axes):
    """A measured residual secant, not proof of SciPy's internal step kind.

    A tiny one-axis move is *consistent with* numerical Jacobian probing. Do
    not assert optimizer intent or invent a trust-region/Jacobian state.
    """
    if before.get('stage')!='ik_iteration' or after.get('stage')!='ik_iteration':
        return None
    ma, mb = before.get('math') or {}, after.get('math') or {}
    if ma.get('seed_index') != mb.get('seed_index'):
        return None
    qa=recorded_joint_state(before,len(axes));qb=recorded_joint_state(after,len(axes))
    if qa is None or qb is None:return None
    delta=qb-qa
    changed=np.flatnonzero(delta!=0)
    if len(changed)!=1:return None
    j=int(changed[0]);dq=float(delta[j])
    try:
        ra=np.asarray(ma['residual'],float);rb=np.asarray(mb['residual'],float)
        if ra.ndim!=1 or rb.shape!=ra.shape or not np.isfinite(ra).all() or not np.isfinite(rb).all():
            return None
        slope=(rb-ra)/dq
    except (ValueError,TypeError,OverflowError,KeyError,ZeroDivisionError):
        return None
    return {'axis':axes[j], 'joint_difference':dq, 'residual_secant':slope.tolist(),
        'small_probe_like': abs(dq)<1.e-4*max(1.,abs(float(qa[j]))),
        'label':'Measured Δresidual / Δjoint; a secant between recorded evaluations, not a stored Jacobian column'}
