"""Atomic original-order profiled wall proposal with independent stroke arrivals."""
import numpy as np

from .audit import PlanningError
from .deposition_recovery import EdgeTrial, _RETRYABLE, seam_overlap
from .future_access import local_access_scope, local_short_targets, preserves_future_access
from .height_profile import print_height_profile
from .math3d import PATH_POSITION_EPSILON, unit
from .position_budget import position_budget, first_piece_length


def try_independent_wall(p, path, mapped, points, normals, ends, strategies, amounts, thickness):
    if (mapped.thickness_scales is None or path.role != 'wall' or path.front is not None
            or path.arc is not None or path.annular_axis is not None or path.widths is not None
            or path.extrusion is not None or not p._field_active or p._curve is not None
            or getattr(p, '_verify_prefix', None) is not None or p.settings.intent != 'auto'
            or p.settings.intent_regions or getattr(p, '_in_profiled_seam_trial', False)
            or len(ends) < 3 or len(ends) > 16 or len(points) != len(ends)+1
            or np.linalg.norm(points[-1]-points[0]) > PATH_POSITION_EPSILON
            or not np.array_equal(ends, np.arange(1, len(points)))
            or len(amounts) != len(ends) or not np.isfinite(amounts).all()
            or not np.all(amounts > 0) or not p.world.has_material_geometry()
            or p.world.material_geometry is not p.support or p.world.assumed_solids):
        return False
    trial = EdgeTrial(p)
    t = trial.planner
    heights = thickness * mapped.thickness_scales
    try:
        with t.audit.deadline(p.settings.segment_time_limit, operation='independent_wall'):
            for pos, i in enumerate(ends):
                start, end = points[i-1:i+1]
                tangent = unit(end-start)
                rotary = bool(strategies[pos])
                h = heights[i-1:i+1]
                length = first_piece_length(np.linalg.norm(end-start), h, thickness)
                t._layer_thickness = float(h[0])
                with position_budget(t, length) as limit:
                    t.travel_to(start, normals[i-1], tangent, rotary)
                if np.linalg.norm(t._actual_point()-start) > limit + 1e-10:
                    return False
                t.current_point = start.copy()
                before = len(t.support.beads)
                first_command = len(t.plan.instructions)
                targets = local_short_targets(points, ends, pos, t.settings, t._path_index)
                with local_access_scope(t, targets):
                    print_height_profile(t, start, end, normals[i-1], normals[i], tangent,
                                         rotary, float(amounts[i-1]), h,
                                         mapped.volume_scales[i-1:i+1], thickness)
                # Each original stroke owns its integrated flow. Surplus on
                # another stroke must never compensate for missing material.
                expected = float(amounts[i-1])
                actual = sum(cmd.extrusion for cmd in t.plan.instructions[first_command:]
                             if cmd.kind == 'extrude')
                if (not np.isfinite(actual) or actual <= 0
                        or abs(actual-expected) > .05*expected + 1e-12
                        or len(t.support.beads) <= before
                        or not np.allclose(t.current_point,end,atol=1e-8,rtol=0)
                        or not t.world.check_pose(t.kinematics.forward(t.q),end).clear):
                    return False
                if pos and not seam_overlap(t.support.beads[before-1], t.support.beads[before]):
                    return False
                t.audit.checkpoint()
            if not seam_overlap(t.support.beads[-1], t.support.beads[trial.b]):
                return False
            if not preserves_future_access(p, trial):
                return False
            t.audit.checkpoint()
    except PlanningError as exc:
        if exc.code not in _RETRYABLE:
            raise
        t.audit.reject(exc)
        return False
    trial.commit()
    return True
