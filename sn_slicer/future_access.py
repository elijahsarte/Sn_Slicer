"""Bounded advisory lookahead against newly deposited oriented capsule prisms."""
from contextlib import contextmanager

import numpy as np

from .math3d import transform_points, PATH_POSITION_EPSILON


def future_targets(cursor, chunk, path, mapped, settings):
    """Peek one prepared field contour, preserving its original cursor index."""
    if mapped.thickness_scales is None or not hasattr(cursor, 'restore'):
        return ()
    item = next(cursor, None)
    if item is None:
        return ()
    cursor.restore([item])
    index, (_, following) = item
    points = following.points
    indices = np.linspace(0, len(points)-1, min(16, len(points)), dtype=int)
    return tuple((index, point, settings.position_tolerance)
                 for point in transform_points(chunk.to_part, points[indices]))


@contextmanager
def contour_access_scope(planner, cursor, chunk, path, mapped, whole):
    """Use the same next-contour targets on fresh and resumed source edges."""
    prior = getattr(planner, '_future_access_targets', ())
    planner._future_access_targets = (
        future_targets(cursor, chunk, path, mapped, planner.settings) if whole else ())
    try:
        yield
    finally:
        planner._future_access_targets = prior


def local_short_targets(points, ends, position, settings, path_index):
    """Screen nearby short returns, excluding samples continuing the same line."""
    i = int(ends[position])
    direction = points[i] - points[i-1]
    length = np.linalg.norm(direction)
    if length <= PATH_POSITION_EPSILON:
        return ()
    direction = direction / length
    targets = []
    for j in ends[position+1:position+9]:
        delta = points[j] - points[i]
        if np.linalg.norm(points[j]-points[j-1]) > settings.line_width:
            continue
        if np.linalg.norm(delta) <= PATH_POSITION_EPSILON:
            continue
        if delta @ direction > 0 and np.linalg.norm(np.cross(delta, direction)) <= PATH_POSITION_EPSILON:
            continue
        targets.append((path_index, points[j].copy(), settings.position_tolerance))
    return tuple(targets)


@contextmanager
def local_access_scope(planner, targets):
    prior = getattr(planner, '_local_future_access_targets', ())
    planner._local_future_access_targets = targets
    try:
        yield
    finally:
        planner._local_future_access_targets = prior


def _contains_ball(bead, point, radius):
    center, axes, half = bead
    x, y, z = (point-center) @ axes
    return (abs(z) + radius + 1e-9 < half[2]
            and np.hypot(max(0., abs(x)-half[0]), y) + radius + 1e-9 < half[1])


def _preserves(p, trial, targets, stage):
    for index, point, radius in targets:
        for bead in trial.planner.support.beads[trial.b:]:
            if _contains_ball(bead, point, radius):
                p.audit.emit(stage, 'Proposed material encloses a future target tolerance ball',
                             data=dict(contour=index, point=point, radius_mm=radius,
                                       bead_center=bead[0], bead_axes=bead[1], bead_half=bead[2]))
                return False
    return True


def preserves_future_access(p, trial):
    return _preserves(p, trial, getattr(p, '_future_access_targets', ()), 'future_access_declined')


def preserves_local_access(p, trial):
    return _preserves(p, trial, getattr(p, '_local_future_access_targets', ()), 'local_future_access_declined')
