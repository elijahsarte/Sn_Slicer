"""Interpret only explicitly recorded geometric quantities from audit JSON.

All points and vectors carry a coordinate-frame label.  We never assume
that a numerical triple is a geometric vector just because it has length 3.
This module intentionally has no Qt/VTK dependency so diagnosis is testable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


POINT_KEYS = (
    ("point_part", "Surface / requested point", "part"),
    ("point", "Requested point", "part"),
    ("start", "Segment start", "part"),
    ("end", "Segment end", "part"),
    ("midpoint", "Subdivision midpoint", "part"),
    ("from", "Segment start", "part"),
    ("target_world", "Target tool tip", "world"),
    ("target", "Target tool tip", "world"),
    ("tcp_world", "Calculated tool tip", "world"),
    ("TCP", "Calculated tool tip", "world"),
)
VECTOR_KEYS = (
    ("normal_part", "Surface normal", "part"),
    ("normal", "Surface normal", "part"),
    ("tangent_part", "Path tangent", "part"),
    ("tangent", "Path tangent", "part"),
    ("tool_up_world", "Current tool direction", "world"),
    ("tool_up", "Current tool direction", "world"),
    ("normal_world", "Requested tool direction", "world"),
    ("target_up", "Requested tool direction", "world"),
    ("position_error_world", "Tool-tip position error", "world"),
    ("tangent_world", "Requested path tangent", "world"),
    ("tool_tangent_world", "Calculated tool tangent", "world"),
)


def vec3(value):
    """Return a finite geometric triple, or None; do not guess units/frames."""
    if value is None or isinstance(value, (str, bytes, dict)):
        return None
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if out.shape == (3,) and np.isfinite(out).all() else None


def array3(value, limit=1500):
    """Accepted explicitly named contour/path arrays only; bound rendering work."""
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if out.ndim != 2 or out.shape[1] != 3 or not 2 <= len(out) <= 2_000_000:
        return None
    if len(out) > limit:
        ids = np.unique(np.linspace(0, len(out)-1, limit).astype(int))
        out = out[ids]
    return out if np.isfinite(out).all() else None


def serializable(value):
    if isinstance(value, np.ndarray): return serializable(value.tolist())
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [serializable(v) for v in value]
    return value


@dataclass
class Geometry:
    points: dict[str, list[dict]] = field(default_factory=lambda: {"part": [], "world": []})
    vectors: dict[str, list[dict]] = field(default_factory=lambda: {"part": [], "world": []})
    paths: dict[str, list[dict]] = field(default_factory=lambda: {"part": [], "world": []})
    matrices: list[dict] = field(default_factory=list)
    calculations: list[dict] = field(default_factory=list)
    context: dict = field(default_factory=dict)
    stage: str = ""
    note: str = ""
    sample_count: int = 0

    def frames(self):
        return [f for f in ("part", "world") if self.points[f] or self.vectors[f] or self.paths[f]]

    def focus(self, frame):
        if self.points.get(frame):
            names = ("Surface / requested point", "Requested point", "Target tool tip", "Calculated tool tip")
            for name in names:
                for item in self.points[frame]:
                    if item['name'] == name: return np.asarray(item['value'], dtype=float)
            return np.asarray(self.points[frame][0]['value'], dtype=float)
        if self.paths.get(frame):return np.asarray(self.paths[frame][0]['value'][0],dtype=float)
        return None


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _unwrapped(record):
    """Allow both standalone failure.json and a 'stage: failure' audit event."""
    record = _mapping(record)
    data = _mapping(record.get('data'))
    if record.get('stage') == 'failure' and ('details' in data or 'geometry_debug' in data):
        return data, record.get('stage', 'failure'), _mapping(record.get('context') or data.get('context'))
    return record, record.get('stage') or record.get('type', 'record'), _mapping(record.get('context'))


def _collect(geo, payload, label):
    payload = _mapping(payload)
    for key, name, frame in POINT_KEYS:
        value = vec3(payload.get(key))
        if value is not None:
            if not any(np.array_equal(value, v['value']) and v['name']==name for v in geo.points[frame]):
                geo.points[frame].append(dict(name=name, key=key, source=label, value=value.tolist()))
    for key, name, frame in VECTOR_KEYS:
        value = vec3(payload.get(key))
        if value is not None:
            if not any(np.array_equal(value, v['value']) and v['name']==name for v in geo.vectors[frame]):
                geo.vectors[frame].append(dict(name=name, key=key, source=label, value=value.tolist()))
    start, end = vec3(payload.get('start')), vec3(payload.get('end'))
    if start is not None and end is not None:
        geo.paths['part'].append(dict(name='Recorded endpoint chord (not a curved arc)', source=label,
                                      value=[start.tolist(),end.tolist()]))
    for key in ('contour', 'path_points', 'actual_points'):
        path = array3(payload.get(key)) if key in payload else None
        if path is not None:
            geo.paths['part'].append(dict(name=key.replace('_', ' ').capitalize(), source=label, value=path.tolist()))
    for key in ('q', 'current_q', 'axis_names', 'axis_limits', 'residual',
                'weighted_position_residual','weighted_normal_residual',
                'weighted_tangent_residual','weighted_joint_regularizer',
                'sum_of_squared_residuals', 'scipy_half_squared_cost',
                'seed_index', 'iteration', 'rotary'):
        if key in payload and payload[key] is not None:
            geo.calculations.append(dict(name=key.replace('_',' ').capitalize(),key=key,
                                         source=label,value=serializable(payload[key])))
    for key in ('jacobian', 'jacobian_estimate', 'bed_part_to_world', 'chunk_frame', 'frames'):
        if key in payload:
            geo.matrices.append(dict(name=key.replace('_', ' ').capitalize(), key=key,
                                     source=label, value=serializable(payload[key])))


def geometry_from_json(record, sample_index=-1):
    root, stage, context = _unwrapped(record)
    geo = Geometry(stage=str(stage), context=context)
    # Original failure.json supplies location in details and earlier iteration
    # samples in geometry_debug, while ordinary events use data/math/visual.
    _collect(geo, root, 'record')
    _collect(geo, root.get('details'), 'failure details')
    _collect(geo, root.get('math'), 'recorded math')
    _collect(geo, root.get('data'), 'event data')
    _collect(geo, root.get('visual'), 'recorded visualization')
    _collect(geo, _mapping(root.get('visual')).get('instruction'), 'instruction')
    # Only named and recorded geometry is used. A frame matrix by itself does
    # not create an invented point, and a q vector is NOT a 3D spatial vector.
    debug = _mapping(root.get('geometry_debug'))
    geo.sample_count = len(debug.get('recent_solver_evaluations', []))
    segment = _mapping(debug.get('current_segment'))
    _collect(geo, segment, 'active segment at failure')
    if geo.sample_count:
        sample = debug['recent_solver_evaluations'][sample_index]
        _collect(geo, sample, 'recorded solver evaluation')
    result = _mapping(debug.get('last_completed_solver_result'))
    if result:
        # Completed solutions may belong to a *different* segment. Do not
        # overlay their points with a failed segment's live solver samples.
        if not geo.sample_count:
            _collect(geo, result, 'completed solver result')
        elif 'jacobian' in result:
            geo.matrices.append(dict(name='Jacobian of last completed solve (possibly earlier segment)',
                                     key='jacobian', source='completed solve',
                                     value=serializable(result['jacobian'])))
    estimate = _mapping(debug.get('finite_difference_jacobian'))
    if estimate.get('columns'):
        geo.matrices.append(dict(name='Estimated residual Jacobian columns', key='finite_difference_jacobian',
                                 source='reconstructed from recorded solver evaluations', value=estimate))
    if context.get('chunk_frame') is not None:
        geo.matrices.append(dict(name='Chunk frame', key='chunk_frame',source='evaluation context',value=context['chunk_frame']))
    if not geo.frames():
        geo.note = 'This JSON has no recorded 3D point, vector, or contour. No geometry has been invented.'
    elif 'world' not in geo.frames():
        geo.note = 'Only part-space geometry was recorded. Joint poses and world-space tool errors cannot be reconstructed from this JSON alone.'
    else:
        geo.note = 'Part-space and world-space values are shown separately; do not superimpose them without an explicit transform.'
    return geo


def observed_jacobian(samples):
    """Reconstruct only demonstrable one-axis residual differences.

    This is *not* guaranteed to be the exact Jacobian held by SciPy: it is an
    observation of evaluations actually performed and is labeled accordingly.
    """
    best = None
    for i, base in enumerate(samples):
        try:
            q0 = np.asarray(base['q'], dtype=float)
            r0 = np.asarray(base['residual'], dtype=float)
            seed = base.get('seed_index')
        except (KeyError, ValueError, TypeError): continue
        if q0.ndim != 1 or r0.ndim != 1 or not np.isfinite(q0).all() or not np.isfinite(r0).all(): continue
        columns = {}
        for trial in samples[i+1:i+max(20,len(q0)+3)]:
            if trial.get('seed_index') != seed: break
            try:
                q = np.asarray(trial['q'], dtype=float); r=np.asarray(trial['residual'], dtype=float)
            except (KeyError,ValueError,TypeError): continue
            if q.shape != q0.shape or r.shape != r0.shape: continue
            delta=q-q0
            changed=np.flatnonzero(delta != 0)
            if len(changed)!=1: continue
            j=int(changed[0]); h=delta[j]
            if abs(h) > 1e-3*(1+abs(q0[j])) or not np.isfinite(h) or not np.isfinite(r).all(): continue
            columns[str(j)]=dict(joint_index=j, step=float(h), derivatives=((r-r0)/h).tolist())
        if columns and (best is None or (len(columns),i) >= (len(best['columns']),best['_i'])):
            best=dict(_i=i, seed_index=seed, base_q=q0.tolist(), base_residual=r0.tolist(),
                      row_count=len(r0), column_count=len(q0), columns=columns,
                      provenance='observed one-axis finite differences of the recorded residual calls; partial matrix, not the internal SciPy Jacobian')
    if best:best.pop('_i')
    return best


def merge_scene_labels(anchors, tolerance=0.05):
    """Merge labels for coincident/nearby recorded 3D quantities.

    The numerical values remain separate in the inspector; these are *label*
    clusters, not a claim that the underlying points or vectors are equal.
    Render the result as one VTK label actor so collision detection works
    across all labels, instead of creating a separate actor for each one.
    """
    groups = []
    tolerance = max(float(tolerance), 0.)
    for name, position in anchors:
        point = vec3(position)
        if point is None:
            continue
        match = next((group for group in groups
                      if np.linalg.norm(point-group['position']) <= tolerance), None)
        if match is None:
            groups.append({'position': point.copy(), 'names': [str(name)], 'count': 1})
        else:
            if str(name) not in match['names']:
                match['names'].append(str(name))
            match['position'] = ((match['position']*match['count'] + point)/ (match['count'] + 1))
            match['count'] += 1
    return [{'position': group['position'].tolist(),
             'label': ' / '.join(group['names']) if len(group['names']) <= 2
                      else group['names'][0] + f" + {len(group['names'])-1} nearby quantities",
             'names': list(group['names'])} for group in groups]


def geometry_from_many(records):
    """Overlay independently recorded events without inventing geometry.

    Each item remains tagged by its source event, so even coincident points,
    independent chunks and world/part coordinate frames remain distinguishable.
    """
    records = list(records)
    if len(records) == 1:
        return geometry_from_json(records[0])
    geo = Geometry(stage=f'{len(records)} selected events',
                   context={'selected_events': len(records)},
                   note='Recorded geometry only. Colours identify quantity types; event numbers identify sources. '
                        'Part-space and world-space coordinates are never combined.')
    for index, record in enumerate(records):
        individual = geometry_from_json(record)
        number = record.get('sequence', index + 1) if isinstance(record, dict) else index + 1
        prefix = f'#{number} {individual.stage}'
        for frame in ('part', 'world'):
            for category in ('points', 'vectors', 'paths'):
                target = getattr(geo, category)[frame]
                for item in getattr(individual, category)[frame]:
                    target.append({**item, 'record_id': index,
                                   'caption': f'{prefix}: {item["name"]}',
                                   'source': f'{prefix} / {item["source"]}'})
        for category in ('matrices', 'calculations'):
            for item in getattr(individual, category):
                getattr(geo, category).append({**item, 'source': f'{prefix} / {item["source"]}',
                                                'name': f'{prefix}: {item["name"]}'})
    return geo
