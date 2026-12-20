"""Append-only exact physical state pages, independent of diagnostic replay.

Pages are committed with the path checkpoint that owns them. A page contains
only newly appended occupancy and oriented beads, not a quadratic full copy.
Old journals without pages retain the verified FK reconstruction path.
"""
import numpy as np


def checkpoint_index(instructions, checkpoints, path_states=None):
    """Index complete chronological boundaries in one pass, not per seek."""
    # Later checkpoints can repeat a prefix after recovery. Preserve the old
    # last-record-wins rule for dimensions and chronological tie ordering.
    events = sorted(enumerate(checkpoints), key=lambda pair: (pair[1].get('instructions', -1), pair[0]))
    beads, boundaries, pages, bead_events = {}, [], [], []
    path_states = path_states or {}
    sphere_count = bead_count = 0
    material_complete = True
    cursor = 0
    page_start = 0
    missing = set()
    for _, checkpoint in events:
        n = checkpoint.get('instructions', -1)
        if not 0 < n <= len(instructions):
            continue
        while cursor < n:
            if instructions[cursor].kind == 'extrude':
                if cursor not in beads: missing.add(cursor)
            cursor += 1
        bead_events.append((n,checkpoint.get('beads', [])))
        for i, height, width in checkpoint.get('beads', []):
            beads[i] = (height, width)
            missing.discard(i)
        page = checkpoint.get('material_page')
        if page is not None:
            # A recovered child may publish a complete prefix at offset zero.
            # Accept a restart only if the whole preceding state is present.
            if page.get('sphere_start') == page.get('bead_start') == 0:
                page_start = len(pages); sphere_count = bead_count = 0; material_complete = True
            if (page.get('sphere_start') != sphere_count or page.get('bead_start') != bead_count):
                material_complete = False
            else:
                sphere_count += len(page['centers']); bead_count += len(page['bead_centers'])
                pages.append(page)
        page_range = (page_start, len(pages)) if material_complete and page is not None else None
        partial = checkpoint.get("edge_position") is not None
        if not partial and (checkpoint.get('incomplete_edge') or 'path_state_id' in checkpoint
                            or 'path_runtime' in checkpoint):
            # The cursor was lost. Never promote an unfinished source path
            # to a completed contour. Earlier targets remain verifiable.
            continue
        if not missing and (not partial or (page_range is not None and checkpoint.get("path_state_id") in path_states)):
            boundaries.append((n, checkpoint, page_range))
    return boundaries, bead_events, pages


def capture_page(world, support, start):
    a, b = start
    centers = np.asarray(world.centers[a:], dtype=float).reshape(-1, 3)
    radii = np.asarray(world.radii[a:], dtype=float)
    beads = support.beads[b:]
    if beads:
        c, axes, halves = (np.asarray(x, dtype=float) for x in zip(*beads))
    else:
        c, axes, halves = np.empty((0,3)), np.empty((0,3,3)), np.empty((0,3))
    return dict(sphere_start=a, bead_start=b, centers=centers, radii=radii,
                bead_centers=c, bead_axes=axes, bead_halves=halves,
                complete_geometry=world.has_material_geometry())


def decode_pages(pages):
    """Validate exact shapes/contiguity before mutating a live planner."""
    arrays = [[], [], [], [], []]
    a = b = 0
    for page in pages:
        if page['sphere_start'] != a or page['bead_start'] != b:
            raise ValueError('Noncontiguous material-state pages')
        centers, radii, c, axes, halves = [np.asarray(page[k], dtype=float) for k in
            ('centers','radii','bead_centers','bead_axes','bead_halves')]
        # Empty lists arise from older text replay array encoding.
        if not centers.size:centers=centers.reshape(0,3)
        if not c.size:c=c.reshape(0,3)
        if not axes.size:axes=axes.reshape(0,3,3)
        if not halves.size:halves=halves.reshape(0,3)
        if centers.ndim!=2 or centers.shape[1]!=3 or c.ndim!=2 or c.shape[1]!=3:
            raise ValueError("Invalid material-state center shape")
        if (radii.shape != (len(centers),) or axes.shape != (len(c),3,3) or halves.shape != c.shape
                or not all(np.isfinite(v).all() for v in (centers,radii,c,axes,halves))
                or np.any(radii<=0) or np.any(halves<=0)):
            raise ValueError('Invalid material-state page')
        for target, v in zip(arrays,(centers,radii,c,axes,halves)): target.append(v)
        a+=len(centers);b+=len(c)
    decoded = tuple(np.concatenate(v,axis=0) for v in arrays)
    # Bead projection and contact use the transpose as the inverse frame.
    # Validate in bounded batches without modifying the recorded geometry.
    frames = decoded[3]
    identity = np.eye(3)
    for start in range(0, len(frames), 4096):
        block = frames[start:start+4096]
        with np.errstate(over='ignore', invalid='ignore'):
            gram = block.transpose(0, 2, 1) @ block
            valid = np.all(np.abs(gram - identity) <= 1e-6, axis=(1, 2))
        if not valid.all():
            index = start + int(np.flatnonzero(~valid)[0])
            raise ValueError(f'Invalid material-state bead frame at index {index}')
    return decoded


def validate_edge_boundary(state, checkpoint, bead_count):
    """Validate a partial cursor against its own ordered source-edge table."""
    from .audit import PlanningError

    def integer(value):
        return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

    try:
        position = checkpoint['edge_position']
        limit = state['support_limit']
        ends = np.asarray(state['ends'])
        valid = (state['id'] == checkpoint['path_state_id']
                 and ends.ndim == 1 and ends.dtype.kind in 'iu'
                 and len(ends) == len(state['strategies'])
                 and integer(position) and 0 <= position < len(ends)
                 and integer(limit) and 0 <= limit <= bead_count
                 and 0 < ends[0] and ends[-1] < len(state['points'])
                 and np.all(ends[1:] > ends[:-1]))
    except (KeyError, TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise PlanningError('RESUME_GEOMETRY_MISMATCH',
                            'Invalid source-edge cursor, endpoint order or frozen support boundary')
    return int(position), int(limit)


def validate_edge_progress(state, checkpoint, commands):
    """Compare the cursor with the accepted nominal command, independent of FK."""
    from .audit import PlanningError

    try:
        position = checkpoint['edge_position']
        begin = state['path_begin']
        count = len(commands)
        valid = (type(position) is int and 0 <= position < len(state['ends'])
                 and type(begin) is int and 0 <= begin <= count
                 and count == checkpoint['instructions'])
        if valid and position == 0:
            valid = count == begin
        elif valid:
            end = state['ends'][position-1]
            command = commands[-1]
            target = np.asarray(state['points'][end], dtype=float)
            point = np.asarray(command.point, dtype=float)
            valid = (count > begin and command.kind == 'extrude'
                     and target.shape == point.shape == (3,)
                     and np.isfinite(target).all()
                     and np.allclose(point, target, rtol=0., atol=1e-10))
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise PlanningError('RESUME_GEOMETRY_MISMATCH',
                            'Saved source-edge progress disagrees with the command prefix',
                            instruction=len(commands))
