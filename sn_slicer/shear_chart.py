"""Bounded affine height-shear chart candidates (original implementation).

A field domain with horizontal overhangs can fail every bounded rotation-field
candidate while its layer ordering is repairable by tilting the whole part
above the fixed build plane.  The shear map is

    W(x, y, z) = (x, y, z + w(z) * (p*x + q*y - c)),   c = min(p*x + q*y),

with a smoothstep ramp w from 0 at the ramp start to 1 at the ramp end.  Its
exact Jacobian determinant is 1 + w'(z) * (p*x + q*y - c), which is positive
everywhere because w' >= 0 and p*x + q*y - c >= 0.  Every proposal is still
checked by the unchanged fold, substrate, forward-normal and layer-order
gates in RotationField.

Not extracted from main.ipynb; no notebook attribution applies.
"""
from __future__ import annotations

import numpy as np

ANGLES = 16
SLOPE_RATIOS = (1.4, 1.75, 2.05)
CANDIDATE_LIMIT = 48
PARTIAL_CANDIDATES = 12
MAX_BEST_UNCOVERED_FRACTION = 0.05


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def overhang_slopes(surface, settings, bed_z):
    """Horizontal underside gradients and areas of non-bed overhanging faces."""
    normals = np.asarray(surface.face_normals, dtype=float)
    centers = np.asarray(surface.triangles_center, dtype=float)
    areas = np.asarray(surface.area_faces, dtype=float)
    overhang = ((normals[:, 2] < -np.sin(np.deg2rad(settings.max_overhang)))
                & (centers[:, 2] > bed_z + settings.layer_height))
    if not np.any(overhang):
        return np.empty((0, 2)), np.empty(0)
    slopes = -normals[overhang, :2] / normals[overhang, 2, None]
    return slopes, areas[overhang]


def shear_candidates(surface, settings, bed_z, *, ramp_start=None, ramp_end):
    """Rank affine height-shear vectors (p, q) for a fixed horizontal plane.

    Each overhanging face with underside gradient g accepts the shear u=(p, q)
    when |g + u| >= tan(max_overhang).  Candidates on a bounded polar lattice
    are ranked by the area-weighted remaining slope deficit.  The caller gives
    ramp_start (the fixed plane or the top of cells touching the fixed
    vertices) and ramp_end (two layer heights below the first unsupported
    layer height) so overhanging cells stay inside the shear-null (w = 1)
    region while cells near the fixed plane keep their original layer planes.
    """
    slopes, areas = overhang_slopes(surface, settings, bed_z)
    if not len(slopes):
        return []
    ramp_start = float(bed_z if ramp_start is None else max(ramp_start, bed_z))
    ramp_end = float(ramp_end)
    if ramp_end - ramp_start < max(settings.layer_height, settings.chord_tolerance):
        return []
    slope_limit = float(np.tan(np.deg2rad(settings.max_overhang)))
    total_requirement = float(np.sum(areas) * slope_limit)
    proposals = []
    for direction in range(ANGLES):
        angle = 2.0 * np.pi * direction / ANGLES
        ux, uy = float(np.cos(angle)), float(np.sin(angle))
        for ratio in SLOPE_RATIOS:
            p = slope_limit * ratio * ux
            q = slope_limit * ratio * uy
            combined = np.linalg.norm(slopes + np.array([p, q]), axis=1)
            uncovered = float(np.sum(areas * np.maximum(0.0, slope_limit - combined)))
            proposals.append({"p": p, "q": q, "angle_deg": float(np.rad2deg(angle)),
                              "slope_ratio": ratio, "uncovered_overhang_area_mm2": uncovered,
                              "ramp_start_mm": ramp_start, "ramp_end_mm": ramp_end})
    proposals.sort(key=lambda item: (item["uncovered_overhang_area_mm2"], item["slope_ratio"],
                                     item["angle_deg"]))
    best = proposals[0]["uncovered_overhang_area_mm2"]
    if total_requirement > 0 and best > MAX_BEST_UNCOVERED_FRACTION * total_requirement:
        return []
    if best <= 0.0:
        tolerance = 1e-12 * max(1.0, total_requirement)
        proposals = [item for item in proposals if item["uncovered_overhang_area_mm2"] <= tolerance]
    else:
        proposals = proposals[:PARTIAL_CANDIDATES]
    return proposals[:CANDIDATE_LIMIT]


def apply_shear(original, fixed, fixed_positions, proposal):
    """Apply the affine height shear and restore the exact fixed vertices."""
    p, q = proposal["p"], proposal["q"]
    ramp_start, ramp_end = proposal["ramp_start_mm"], proposal["ramp_end_mm"]
    horizontal = p * original[:, 0] + q * original[:, 1]
    horizontal = horizontal - horizontal.min()
    ramp = smoothstep((original[:, 2] - ramp_start) / (ramp_end - ramp_start))
    warped = original.copy()
    warped[:, 2] += ramp * horizontal
    warped[fixed] = fixed_positions
    return warped


def chart_parameters(proposal, original):
    """Store the exact analytic chart constants for an accepted shear."""
    p, q = float(proposal["p"]), float(proposal["q"])
    horizontal = p * original[:, 0] + q * original[:, 1]
    return {"p": p, "q": q, "c": float(horizontal.min()),
            "ramp_start_mm": float(proposal["ramp_start_mm"]),
            "ramp_end_mm": float(proposal["ramp_end_mm"])}


def _warped_height_component(z, h, ramp_start, span):
    t = (z - ramp_start) / span
    if t <= 0.:
        return z, 0., 0.
    if t >= 1.:
        return z + h, 1., 0.
    w = t * t * (3. - 2. * t)
    return z + w * h, w, 6. * t * (1. - t) / span


def analytic_map_point(point, chart):
    """Exact inverse of the smooth affine height shear and its build normal.

    W(x, y, z) = (x, y, z + w(z) * (p*x + q*y - c)).  The x and y
    coordinates are unchanged; z is solved by bracketed bisection on the
    strictly increasing inverse equation.  Returns (original, normal,
    volume_multiplier, build_gradient, inverse_jacobian).
    """
    x, y, warped_z = (float(v) for v in point)
    p, q, c = chart["p"], chart["q"], chart["c"]
    start, end = chart["ramp_start_mm"], chart["ramp_end_mm"]
    span = end - start
    h = p * x + q * y - c
    if span <= 0. or warped_z <= start or h <= 0.:
        z = warped_z
    else:
        low, high = warped_z - h, warped_z
        for _ in range(60):
            middle = .5 * (low + high)
            value, _, _ = _warped_height_component(middle, h, start, span)
            if value > warped_z:
                high = middle
            else:
                low = middle
        z = .5 * (low + high)
    _, w, derivative = _warped_height_component(z, h, start, span)
    determinant = 1. + derivative * h
    if not np.isfinite(determinant) or determinant <= 0.:
        raise ValueError("nonpositive shear determinant")
    gradient = np.array([w * p, w * q, determinant])
    normal = gradient / np.linalg.norm(gradient)
    inverse_jacobian = np.array([[1., 0., 0.], [0., 1., 0.],
                                 [-w * p / determinant, -w * q / determinant,
                                  1. / determinant]])
    return np.array([x, y, z]), normal, 1. / determinant, gradient, inverse_jacobian


def analytic_gradient(point, chart):
    """Build-plane gradient and determinant at an original-space point."""
    x, y, z = (float(v) for v in point)
    p, q, c = chart["p"], chart["q"], chart["c"]
    start, end = chart["ramp_start_mm"], chart["ramp_end_mm"]
    span = end - start
    h = p * x + q * y - c
    _, w, derivative = _warped_height_component(z, h, start, span)
    determinant = 1. + derivative * h
    return np.array([w * p, w * q, determinant]), determinant
