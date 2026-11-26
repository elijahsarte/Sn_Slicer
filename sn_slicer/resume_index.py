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
    return tuple(np.concatenate(v,axis=0) for v in arrays)
