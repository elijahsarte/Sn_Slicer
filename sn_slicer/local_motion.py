"""Topology-independent local printing mode decisions.

A field or virtual saddle determines *where* a bead belongs; it does not by
itself command machine rotary axes. Prefer a stationary printing posture for a
straight stroke when a single source normal fits the entire stroke. All pose,
collision, deposited-support and flow certification remains in the planner.
"""
from __future__ import annotations
import numpy as np


def field_requires_turn(normals, tolerance_degrees):
    """Whether the input normal chart varies beyond one held normal cone.

    No model names, shape labels or prescribed machine axis order participate.
    A True result is evidence for reorientation *search*, not a prohibition of
    conventional solutions or a claim that rotary deposition must be used.
    """
    values=np.asarray(normals,dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        return True
    sizes=np.linalg.norm(values,axis=1)
    if not np.all(np.isfinite(sizes)) or np.any(sizes < 1e-12):
        return True
    directions=values/sizes[:,None]
    angles=np.degrees(np.arccos(np.clip(directions@directions[0],-1.,1.)))
    return bool(float(angles.max()) > float(tolerance_degrees))


def executed_extrusion_mode(selected_mode, rotary_axes, start_joints, end_joints):
    """Use executed joint motion for basic rotary/conventional annotations.

    Already selected fallbacks and quality-adjustment modes are not erased.
    """
    if selected_mode not in ('rotary','conventional'):
        return selected_mode
    changed=np.abs(np.asarray(end_joints)-np.asarray(start_joints))>1e-7
    rotates=bool(np.any(np.asarray(rotary_axes,dtype=bool)&changed))
    return 'rotary' if rotates else 'conventional'


def rotary_heading_reentry(actual_heading, requested_heading, point, last_fallback, settings,
                           requested_normal=None):
    """Test actual tool-heading fidelity before a bounded rotary re-approach.

    Heading comparison is performed in the same part-space coordinates. The
    angular bound is the configured printing orientation tolerance, not a
    model-dependent contour turn. The distance gate is the existing source
    segment length, preventing retries on every sub-millimetre field piece.
    """
    from .math3d import angle
    actual = np.asarray(actual_heading, dtype=float)
    target = np.asarray(requested_heading, dtype=float)
    if requested_normal is not None:
        normal = np.array(requested_normal, dtype=float, copy=True)
        if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
            return False
        normal /= np.linalg.norm(normal)
        # Identical projection to Kinematics.solve: a field edge can have
        # a source tangent component along its local deposition normal.
        target = target - normal*np.dot(normal, target)
    if (not np.isfinite(actual).all() or not np.isfinite(target).all()
            or np.linalg.norm(actual) < 1e-12 or np.linalg.norm(target) < 1e-12):
        return False
    if last_fallback is not None:
        distance = float(np.linalg.norm(np.asarray(point)-np.asarray(last_fallback)))
        if distance < float(settings.segment_length):
            return False
    return bool(angle(actual, target) > float(settings.orientation_tolerance))


def can_refine_source_edge(length,depth,support_spacing,settings):
    """Bound search refinement, not the length of printable source geometry.

    Half an edge must span a fraction of the finest configured physical
    contact/chord/position resolution. Small *original* segments are still
    evaluated, and every accepted move retains all material and motion checks.
    """
    from .math3d import PATH_POSITION_EPSILON
    resolution=min(float(support_spacing),float(settings.chord_tolerance),float(settings.position_tolerance))
    return depth<12 and length*.5>=max(PATH_POSITION_EPSILON,resolution*.25,float(getattr(settings,"minimum_deposition_segment_mm",.005)))
