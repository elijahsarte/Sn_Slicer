"""Inspectable, extensible, strictly record-backed geometric algorithm trace.

Never invent candidate geometry: diagrams consume event math/data/visual payloads,
not algorithm names. New audit stages automatically get a data diagram and an
expandable record; provide familiar 3-D keys to opt into geometric projection.
All positions are labelled with the coordinate frame recorded by the event.
"""
from __future__ import annotations

import math
import numpy as np


def vector(value):
    if isinstance(value, dict):
        return None
    try:
        a = np.asarray(value, dtype=float)
        if a.shape == (3,) and np.isfinite(a).all():
            return a
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def point_sequence(value, limit=500):
    if isinstance(value, dict):
        return None
    try:
        a = np.asarray(value, dtype=float)
        if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0:
            return None
        step = max(1, int(np.ceil(len(a)/limit)))
        a = a[::step]
        return a if np.isfinite(a).all() else None
    except (TypeError, ValueError, OverflowError):
        return None


def choose(mapping, keys):
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        item = vector(mapping.get(key))
        if item is not None:
            return item
    return None


def _dict(value):
    return value if isinstance(value, dict) else {}


def trace_geometry(event):
    """Return structured observed primitives. None means *not recorded*."""
    data, m, visual = (_dict(event.get(key)) for key in ('data', 'math', 'visual'))
    details = _dict(data.get('details'))
    instruction = _dict(data.get('instruction') or visual.get('instruction'))
    stage = event.get('stage', '')
    geometry = {'stage': stage, 'frame': 'Part / local coordinates',
                'points': {}, 'lines': [], 'vectors': [], 'annotations': [],
                'sampled_geometry': False}
    pts = geometry['points']
    # A transformed IK target and TCP are both in world coordinates; never
    # overplot one of these with a part-frame segment without a transform.
    target = choose(m, ('target', 'target_world'))
    tcp = choose(m, ('TCP', 'tcp_world'))
    if stage == 'inverse_map' and choose(m, ('deformed_point',)) is not None:
        geometry['frame'] = 'Field / part coordinates (two mathematical domains)'
        deformed=choose(m, ('deformed_point',))
        original=choose(m, ('original_point',))
        pts['Deformed-field sample'] = deformed
        if original is not None:
            pts['Mapped original position'] = original
            geometry['lines'].append(('Inverse field correspondence',deformed,original,'mapping'))
        normal=choose(m, ('normal',))
        if normal is not None and original is not None:
            geometry['vectors'].append(('Mapped normal',original,normal))
    elif target is not None or tcp is not None:
        geometry['frame'] = 'Machine / world coordinates'
        if target is not None: pts['Requested tool tip'] = target
        if tcp is not None: pts['Calculated tool tip'] = tcp
        up = choose(m, ('target_up',))
        if up is not None and target is not None:
            geometry['vectors'].append(('Requested surface normal', target, up))
        tool_up = choose(m, ('tool_up',))
        if tool_up is not None and tcp is not None:
            geometry['vectors'].append(('Calculated tool normal', tcp, tool_up))
        if target is not None and tcp is not None:
            geometry['lines'].append(('Tool-tip error', target, tcp, 'error'))
    else:
        start = choose(m, ('source_start', 'point_start', 'start_point', 'from', 'original_point'))
        if start is None: start = choose(data, ('source_start', 'start_point', 'from'))
        end = choose(m, ('source_end', 'point_end', 'original_point'))
        if end is None: end = choose(data, ('source_end', 'point'))
        if end is None: end = choose(details, ('point',))
        if end is None: end = choose(instruction, ('point',))
        midpoint = choose(m, ('midpoint',))
        if midpoint is None: midpoint = choose(data, ('midpoint',))
        if start is not None: pts['Segment start'] = start
        if end is not None: pts['Segment end / requested point'] = end
        if midpoint is not None: pts['Subdivision midpoint'] = midpoint
        if start is not None and end is not None:
            geometry['lines'].append(('Source segment', start, end, 'source'))
        if start is not None and midpoint is not None and end is not None:
            geometry['lines'].append(('First child', start, midpoint, 'first'))
            geometry['lines'].append(('Second child', midpoint, end, 'second'))
        normal = choose(data, ('normal',))
        if normal is None: normal = choose(details, ('normal',))
        if normal is None: normal = choose(instruction, ('normal',))
        if normal is None: normal = choose(m, ('normal',))
        if normal is not None and end is not None:
            geometry['vectors'].append(('Surface normal', end, normal))
    # Collision events include exact world-space component transforms. Project
    # those frame origins; component envelopes are not logged and should not
    # be fabricated as actual collision surfaces.
    frames=m.get('frames')
    if not pts and isinstance(frames,dict):
        origins={}
        for name,matrix in list(frames.items())[:50]:
            try:
                mat=np.asarray(matrix,dtype=float)
                if mat.shape==(4,4) and np.isfinite(mat).all():
                    origins[name]=mat[:3,3]
            except (TypeError,ValueError):pass
        if origins:
            geometry['frame']='Machine / world coordinates'
            geometry['annotations'].append('Colored points are component-frame origins, NOT collision contact surfaces')
            for name,point in origins.items():pts['Component origin: '+name]=point
            pair=data.get('pair') or visual.get('pair')
            if isinstance(pair,(tuple,list)) and len(pair)>=2 and pair[0] in origins and pair[1] in origins:
                geometry['lines'].append(('Reported collision pair',origins[pair[0]],origins[pair[1]],'error'))
    if not pts and isinstance(visual.get('mesh'),dict):
        verts=point_sequence(visual['mesh'].get('vertices'),limit=120)
        if verts is not None:
            geometry['frame']='Part geometry / sampled mesh vertices'
            geometry['sampled_geometry']=True
            for i,pt in enumerate(verts):pts[f'Mesh vertex {i+1}']=pt
    if not pts and isinstance(visual.get('deformed_mesh'),dict):
        verts=point_sequence(visual['deformed_mesh'].get('vertices'),limit=120)
        if verts is not None:
            geometry['frame']='Field-deformed geometry / sampled vertices'
            geometry['sampled_geometry']=True
            for i,pt in enumerate(verts):pts[f'Deformed vertex {i+1}']=pt
    # Dense contour and mapped trajectory records. These are *real* data,
    # not synthetic motion paths.
    for holder, names in ((m, ('points', 'mapped_points', 'field_points')),
                          (visual, ('contour', 'field_points', 'support'))):
        if geometry['frame'].startswith('Machine'):
            break
        for name in names:
            seq = point_sequence(holder.get(name))
            if seq is not None:
                if name == 'field_points':
                    geometry['sampled_geometry'] = True
                    for i, p in enumerate(seq[:60]):
                        pts[f'Field sample {i+1}'] = p
                    vectors = point_sequence(visual.get('field_vectors'),limit=500)
                    if vectors is not None:
                        for i,(p,v) in enumerate(zip(seq[:60],vectors[:60])):
                            geometry['vectors'].append((f'Field direction {i+1}',p,v))
                elif name in ('support',):
                    for i,p in enumerate(seq[:60]):
                        pts[f'Support sample {i+1}'] = p
                elif len(seq) > 1:
                    geometry['lines'].append((name.replace('_', ' ').capitalize(), seq, None, 'polyline'))
                elif len(seq) == 1:
                    pts[name] = seq[0]
                break
    # A recorded numeric value can be explained without treating it as geometry.
    if stage == 'deferred_subdivision' and len(pts) >= 3:
        geometry['annotations'].append('Both child spans are exact recorded subdivision geometry')
    if not pts and not geometry['lines'] and not geometry['vectors']:
        geometry['annotations'].append('This evaluation contains no drawable 3D geometry; showing recorded inputs and results instead')
    return geometry


def trace_location(event):
    """Prefer bed/part-space coordinates for highlighting on the source model."""
    data, m, visual = (_dict(event.get(k)) for k in ('data', 'math', 'visual'))
    details = _dict(data.get('details'))
    instruction = _dict(data.get('instruction') or visual.get('instruction'))
    start = choose(m, ('source_start', 'point_start'))
    end = choose(m, ('source_end', 'point_end', 'point_part'))
    if start is None: start = choose(data, ('source_start','start_point','from'))
    if end is None: end = choose(data, ('source_end','point'))
    if end is None: end = choose(details, ('point',))
    if end is None: end = choose(instruction, ('point',))
    midpoint = choose(data, ('midpoint',))
    if midpoint is None: midpoint = choose(m, ('midpoint',))
    normal = choose(data, ('normal',))
    if normal is None: normal = choose(details, ('normal',))
    if normal is None: normal = choose(instruction, ('normal',))
    return {'start': start, 'end': end, 'midpoint': midpoint, 'normal': normal,
            'context': _dict(event.get('context')),
            'recorded': end is not None or start is not None}


def scalar_details(event):
    """Extract actual recorded scalars for the generic (future-stage) diagram."""
    sources = [('input', _dict(event.get('data'))),
               ('math', _dict(event.get('math')))]
    result = []
    for prefix, mapping in sources:
        for key, val in mapping.items():
            if isinstance(val, bool):
                result.append((f'{prefix}.{key}', str(val)))
            elif isinstance(val, (float, int)) and math.isfinite(float(val)):
                result.append((f'{prefix}.{key}', f'{val:.8g}' if isinstance(val, float) else str(val)))
            elif isinstance(val, str) and len(val) < 80:
                result.append((f'{prefix}.{key}', val))
    return result[:18]


def mathematical_details(event):
    """Only equations supported by recorded inputs, plus labelled derivations."""
    data, m = (_dict(event.get(k)) for k in ('data', 'math'))
    entries = []
    if 'residual' in m:
        try:
            r=np.asarray(m['residual'], dtype=float).ravel()
            if 0 < len(r) <= 256 and np.isfinite(r).all():
                entries.append(('Residual magnitude (derived)',
                    f'‖r‖₂ = √(Σ rᵢ²) = {np.linalg.norm(r):.10g}; components: {np.array2string(r, precision=8, threshold=20)}'))
        except (TypeError, ValueError):
            pass
    t, p=choose(m, ('target',)), choose(m, ('TCP',))
    if t is not None and p is not None:
        diff=p-t
        entries.append(('Tool-tip error (derived)',
            f'TCP − target = {np.array2string(diff, precision=8)}; ‖TCP − target‖₂ = {np.linalg.norm(diff):.10g} mm'))
    a,b=choose(m, ('point_start','source_start')),choose(m, ('point_end','source_end'))
    mid=choose(m, ('midpoint',))
    if a is not None and b is not None:
        entries.append(('Original length (derived)', f'‖B − A‖₂ = {np.linalg.norm(b-a):.10g} mm'))
    if a is not None and b is not None and mid is not None:
        entries.append(('Actual recorded subdivision',
            'A → M → B; A = '+np.array2string(a, precision=7)+
            '; M = '+np.array2string(mid, precision=7)+
            '; B = '+np.array2string(b, precision=7)+
            f'; ‖M−A‖ = {np.linalg.norm(mid-a):.10g}; ‖B−M‖ = {np.linalg.norm(b-mid):.10g} mm'))
    if 'error' in data and 'tolerance' in m:
        try:
            err,tol=float(data['error']),float(m['tolerance'])
            entries.append(('Path tolerance (derived)',f'Error {err:.10g} mm ≤ tolerance {tol:.10g} mm: {err<=tol}'))
        except (ValueError,TypeError):
            pass
    # A formula alone is misleading when the specific operands were not logged.
    if event.get('stage') == 'inverse_map':
        bary=m.get('barycentric')
        if isinstance(bary,(list,tuple)) and bary:
            try:
                weights=np.asarray(bary,dtype=float)
                entries.append(('Barycentric weight sum (derived)',
                    f'Σ λᵢ = {weights.sum():.10g} (expected 1 for a point inside the tetrahedron)'))
            except (TypeError,ValueError):pass
        entries.append(('Inverse field mapping (recorded construction)',
            'P_original = Σ λᵢ V_original,i; deformed point and cell weights are recorded. '
            'The deformation Jacobian and mapped normal are available under recorded mathematics.'))
    if event.get('stage') == 'collision_sample':
        entries.append(('Swept motion sample',
            'Interpolated joint state q(u) = (1−u)q_start + u q_end; inspect fraction, '
            'q and pair in the recorded data. Exact surface contact triangles are not stored.'))
    if event.get('stage') in ('collision','interpolation'):
        entries.append(('Checked path geometry',
            'Joint interpolation is evaluated at sampled poses; position and obstruction '
            'constraints are compared against configured tolerances. The exact checked '
            'samples are recorded separately where state recording is enabled.'))
    if event.get('stage') == 'rotation_field':
        entries.append(('Rotation-field objective',
            str(m.get('objective','The objective expression was not recorded in this evaluation.'))))
    if event.get('stage') == 'ik_iteration':
        entries.append(('Inverse-kinematics objective (implemented in kinematics.py)',
            'minimize Σ rᵢ(q)² subject to axis limits; r_position = 10·(TCP − target), '
            'r_normal = 10·(tool_up − target_up), optional r_tangent = 4·(target_tangent − tool_tangent), '
            'regularizer = 10⁻⁵·(q − q_start)/(q_max − q_min). Individual Jacobian differences '
            'are not logged unless included in the event.'))
    return entries


def subdivision_frame(event, fraction):
    """Progressively reveal exact recorded child segments; no fictitious points."""
    d, m = _dict(event.get('data')), _dict(event.get('math'))
    a=choose(m,('source_start',)); mid=choose(m,('midpoint',)); b=choose(m,('source_end',))
    if any(p is None for p in (a,mid,b)):
        return None
    return a,mid,b,max(0.,min(1.,float(fraction)))
