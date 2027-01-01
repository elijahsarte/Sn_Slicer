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
    cumulative = None
    targets = []
    for j in ends[position+1:position+9]:
        delta = points[j] - points[i]
        if np.linalg.norm(points[j]-points[j-1]) > settings.line_width:
            continue
        chord = float(np.linalg.norm(delta))
        if chord <= PATH_POSITION_EPSILON:
            continue
        if delta @ direction > 0:
            # A straight or smoothly mapped curve ahead is the same stroke.
            # The old exact-collinearity test treated every mapped curvature
            # sample as a distinct return.  A return that goes around a detour
            # has path length clearly longer than its chord; a forward sample
            # on the continuing stroke stays within the geometric chord
            # tolerance of its own arc length.
            if cumulative is None:
                cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            arc = float(cumulative[j] - cumulative[i])
            smooth_limit=max(settings.chord_tolerance, .25*arc)
            if (np.linalg.norm(np.cross(delta, direction)) <= PATH_POSITION_EPSILON
                    or arc - chord <= smooth_limit + 1e-12):
                # Forward mapped curves can bend substantially between dense
                # samples while still being one continuing stroke.  A genuine
                # return around a detour has extra path length larger than
                # both the chord tolerance and a quarter of its own arc.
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


def preserves_beads(p, beads, targets, stage):
    """Test prospective beads against fixed future tolerance balls."""
    for index, point, radius in targets:
        for bead in beads:
            if _contains_ball(bead, point, radius):
                p.audit.emit(stage, 'Proposed material encloses a future target tolerance ball',
                             data=dict(contour=index, point=point, radius_mm=radius,
                                       bead_center=bead[0], bead_axes=bead[1], bead_half=bead[2]))
                return False
    return True


def _preserves(p, trial, targets, stage):
    return preserves_beads(p, trial.planner.support.beads[trial.b:], targets, stage)


def preserves_future_access(p, trial):
    return _preserves(p, trial, getattr(p, '_future_access_targets', ()), 'future_access_declined')


def preserves_local_access(p, trial):
    return _preserves(p, trial, getattr(p, '_local_future_access_targets', ()), 'local_future_access_declined')
