"""Compact, inspectable recipes for exact translated instruction blocks."""
from dataclasses import asdict

import numpy as np


FIELDS = ('kind', 'joints', 'point', 'normal', 'seconds', 'extrusion', 'chunk', 'layer', 'mode', 'role','bead_height')


def recipe(commands, copies=1, height=0., first_copy=0, layer_step=0, timing_guard=False,
           point_axis=None, joint_axis=None):
    result = {'template': [asdict(c) for c in commands], 'copies': copies,
            'height': height, 'first_copy': first_copy, 'layer_step': layer_step,
            'timing_guard': timing_guard}
    if point_axis is not None:result['point_axis']=np.asarray(point_axis).tolist()
    if joint_axis is not None:result['joint_axis']=np.asarray(joint_axis).tolist()
    return result


def records(block):
    """Expand only for file output, recovery or a single completed-chunk view."""
    template, copies = block['template'], block['copies']
    if not isinstance(copies, int) or copies < 1 or len(template)*copies > 1_000_000:
        raise ValueError('Invalid instruction block size')
    if not template:
        return
    height, first, step = block['height'], block['first_copy'], block['layer_step']
    joints = np.asarray([c['joints'] for c in template], dtype=float)
    points = np.asarray([c['point'] for c in template], dtype=float)
    normals = np.asarray([c['normal'] for c in template], dtype=float)
    seconds = np.asarray([c['seconds'] for c in template], dtype=float)
    extrusion = np.asarray([c['extrusion'] for c in template], dtype=float)
    heights=[c.get('bead_height') for c in template]
    if any(h is not None and (not np.isfinite(h) or h<=0) for h in heights):
        raise ValueError('Invalid physical bead height in instruction block')
    layers = np.asarray([c['layer'] for c in template], dtype=int)
    if (joints.ndim != 2 or points.shape != (len(template), 3) or normals.shape != points.shape
            or not all(np.isfinite(a).all() for a in (joints, points, normals, seconds, extrusion))
            or np.any(seconds <= 0) or not np.isfinite(height)):
        raise ValueError('Invalid instruction block coordinates')
    point_axis=np.asarray(block.get('point_axis',[0.,0.,1.]),dtype=float)
    joint_axis=np.asarray(block.get('joint_axis',np.eye(1,joints.shape[1],2)[0]),dtype=float)
    if (point_axis.shape!=(3,) or joint_axis.shape!=(joints.shape[1],)
            or not np.isfinite(point_axis).all() or not np.isfinite(joint_axis).all()
            or abs(np.linalg.norm(point_axis)-1)>1e-8):
        raise ValueError('Invalid instruction translation axes')
    if block.get('timing_guard'):
        seconds = seconds*(1+1e-9)+1e-9
    labels = [[c[k] for c in template] for k in ('kind', 'chunk', 'mode', 'role')]
    # Vectorize numeric transformations once per copy, never call the planner's
    # per-instruction path, kinematics, timing, logging or material routines.
    for copy in range(first, first+copies):
        q, p = joints.copy(), points.copy()
        q += copy*height*joint_axis
        p += copy*height*point_axis
        for values in zip(labels[0], q.tolist(), p.tolist(), normals.tolist(), seconds.tolist(),
                          extrusion.tolist(), labels[1], (layers+copy*step).tolist(), labels[2], labels[3],heights):
            yield dict(zip(FIELDS, values))


def record_at(block, index):
    """Decode one instruction in a translated recipe in constant space."""
    size=len(block['template']);copies=block['copies']
    if not isinstance(copies,int) or copies<1 or size*copies>1_000_000:
        raise ValueError('Invalid instruction block size')
    if not 0<=index<size*copies:raise IndexError(index)
    copy, offset=divmod(index,size)
    return next(records({**block,'template':[block['template'][offset]],
                         'copies':1,'first_copy':block['first_copy']+copy}))


def last_record(block):
    single = {**block, 'template': block['template'][-1:], 'copies': 1,
              'first_copy': block['first_copy']+block['copies']-1}
    return next(records(single))


def event_blocks(event):
    if event.get('stage') == 'instruction_cycle':
        return (event['data']['block'],)
    return event.get('visual', {}).get('instruction_blocks', ())


def interpolated_motion(event):
    blocks = event_blocks(event)
    if blocks:
        # Translated layer recipes advance the layer index. Literal parallel
        # and recovery blocks keep this step at zero.
        return bool(blocks[0]['layer_step'])
    return event.get('context', {}).get('interpolated', False)


def chunk_blocks(instructions, start, cycles):
    """Keep ordinary entry/exit instructions and cycle recipes in print order."""
    result, cursor = [], start
    def literal(begin, end):
        for offset in range(begin, end, 8192):
            result.append(recipe(instructions[offset:min(end, offset+8192)]))
    for begin, end, block in cycles:
        if begin > cursor:
            literal(cursor, begin)
        result.append(block)
        cursor = end
    if cursor < len(instructions):
        literal(cursor, len(instructions))
    return result


def deferred(event):
    return (event.get('context', {}).get('shortcut_chunk', False)
            and event['stage'] not in ('chunk_begin', 'chunk_complete', 'failure', 'shortcut_declined', 'instruction_shortcut','resume_progress','resume'))
