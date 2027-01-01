"""Local source-motion position budgets. No change to global travel/collision tolerances."""
from contextlib import contextmanager
import math


def global_position_tolerance(planner):
    """Configured tolerance for travel, unaffected by a local motion budget."""
    return float(getattr(planner, '_global_position_tolerance',
                         planner.settings.position_tolerance))


def scaled_position_tolerance(settings, length):
    """Zero factor retains compatibility. Positive factors are dimensionless."""
    cap = float(settings.position_tolerance)
    factor = float(getattr(settings, 'segment_position_tolerance_factor', 0.))
    if factor <= 0.:
        return cap
    if not math.isfinite(length) or length < 0.:
        raise ValueError('Invalid source motion length')
    return min(cap, max(float(getattr(settings, "minimum_deposition_tolerance_mm", .000025)), factor*length))


@contextmanager
def position_budget(planner, length):
    """Private settings snapshot: IK proposals and validators see the same cap.

    Do not mutate the configured settings or collision world. Recursive source
    splits can only tighten the active cap. Restore on every exit.
    """
    old = planner.settings
    cap = scaled_position_tolerance(old, length)
    if cap == old.position_tolerance:
        yield cap
        return
    previous = getattr(planner, '_global_position_tolerance', None)
    if previous is None:
        planner._global_position_tolerance = float(old.position_tolerance)
    planner.settings = old.model_copy(update={'position_tolerance': cap})
    try:
        yield cap
    finally:
        planner.settings = old
        if previous is None:
            del planner._global_position_tolerance
        else:
            planner._global_position_tolerance = previous


def first_piece_length(length, heights, thickness):
    """Same scalar-height subdivision used by height_profile (if present)."""
    if heights is None:
        return float(length)
    pieces=max(1, math.ceil(abs(float(heights[1])-float(heights[0]))/(min(.03,float(thickness)*.05)*.25)))
    return float(length)/pieces


def trace_limit(settings, ordinary):
    if getattr(settings, 'segment_position_tolerance_factor', 0.) > 0.:
        return min(ordinary, settings.position_tolerance)
    return ordinary


def length_ok(settings, ratio):
    return ratio <= 1.05 and (not getattr(settings,'segment_position_tolerance_factor',0.) or ratio >= .95)
