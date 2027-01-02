"""Constant-section regions inside an already decomposed chunk.

Uses the same closed-solid predicates, local section frames, polygon topology,
and finite geometric tolerance as chunk preparation. No voxel approximation.
"""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import MultiLineString, Polygon

from .geometry import polygons, section
from .performance import timed


@dataclass
class HomogeneousRegion:
    bottom: float
    top: float
    reference_height: float
    section: object
    tolerance: float
    first_layer: int
    last_layer: int

    def record(self):
        return {"bottom_mm": self.bottom, "top_mm": self.top,
                "reference_height_mm": self.reference_height,
                "first_layer": self.first_layer, "last_layer": self.last_layer,
                "area_mm2": self.section.area,
                "islands": len(polygons(self.section)),
                "holes": sum(len(p.interiors) for p in polygons(self.section)),
                "maximum_boundary_tolerance_mm": self.tolerance}


def _topology(geometry):
    return sorted(len(p.interiors) for p in polygons(geometry))


def _same_section(a, b, tolerance):
    return (not a.is_empty and not b.is_empty and a.is_valid and b.is_valid
            and _topology(a) == _topology(b)
            and a.boundary.hausdorff_distance(b.boundary) <= tolerance
            and a.buffer(tolerance).covers(b) and b.buffer(tolerance).covers(a))


@timed('contours.homogeneity')
def homogeneous_regions(mesh, settings, audit, *, leading_only=False):
    """Prove S(t) is the same polygon for all planes normal to local build Z.

    Chunk attachment framing has already mapped its primary printing axis to
    local Z. This tests mathematical sections, not generated paths or machine
    instructions. Inspect every vertex-height interval, including changes
    between printing layers; machine eligibility is a separate decision.
    """
    if not mesh.is_volume or not np.isfinite(mesh.vertices).all():
        return []
    tolerance = min(1e-6, settings.chord_tolerance*1e-3,
                    settings.line_width*1e-4)
    levels = np.unique(mesh.vertices[:, 2])
    verts = mesh.vertices
    faces = mesh.faces
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    z0, z1, z2 = verts[f0, 2], verts[f1, 2], verts[f2, 2]
    low = np.minimum(np.minimum(z0, z1), z2)
    high = np.maximum(np.maximum(z0, z1), z2)
    x0, y0 = verts[f0, 0], verts[f0, 1]
    x1, y1 = verts[f1, 0], verts[f1, 1]
    x2, y2 = verts[f2, 0], verts[f2, 1]
    ax, ay = x1-x0, y1-y0
    bx, by = x2-x0, y2-y0
    cx, cy = x2-x1, y2-y1
    max_sq = np.maximum(np.maximum(ax*ax+ay*ay, bx*bx+by*by), cx*cx+cy*cy)
    area2 = np.abs(ax*by-ay*bx)
    # Exact algebraic equivalent of area2 / sqrt(max_sq) > tolerance (and False
    # when max_sq == 0 since area2 == 0).
    is_lateral = (area2*area2) > (tolerance*tolerance*max_sq)
    widths = np.diff(levels)
    middle = levels[:-1]+widths/2
    significant = widths > 2*tolerance

    def active_count(mask):
        starts = np.searchsorted(np.sort(low[mask]), middle, side='left')
        ends = np.searchsorted(np.sort(high[mask]), middle, side='right')
        return starts-ends

    # Strict starts minus inclusive ends implements the original
    # low < z < high predicate, including tied vertex levels.
    spans = high > low
    eligible = significant & (active_count(spans) > 0) & (active_count(spans & is_lateral) == 0)
    if leading_only:
        # Inspect only the contiguous first run of eligible vertex slabs.
        significant_ids = np.flatnonzero(significant)
        if not len(significant_ids) or not eligible[significant_ids[0]]:
            return []
        bad = significant_ids[~eligible[significant_ids]]
        if len(bad):
            eligible[bad[0]:] = False
    limit = 128 if leading_only else 4096
    if np.count_nonzero(eligible) > limit:
        audit.emit("homogeneity", "Homogeneity analysis reached its section proof budget",
                   data={"regions": [], "vertex_planes": len(levels), "eligible_intervals": int(eligible.sum()),
                         "limit": limit})
        return []
    regions, pending = [], None
    # A rejected significant interval breaks a region. Near-coincident vertex
    # planes continue to be skipped without changing region continuity.
    breaks = np.cumsum(significant & ~eligible)
    h, base = settings.layer_height, mesh.bounds[0, 2]
    eligible_ids = np.flatnonzero(eligible)
    if not leading_only and len(eligible_ids):
        # Any contiguous run between breaks shorter than 4*h cannot produce a
        # region surviving the minimum-height check below.
        group_ids = breaks[eligible_ids]
        boundaries = np.flatnonzero(np.diff(group_ids)) + 1
        starts_g = np.r_[0, boundaries]
        ends_g = np.r_[boundaries, len(eligible_ids)]
        keep = np.zeros(len(eligible_ids), dtype=bool)
        for s_idx, e_idx in zip(starts_g, ends_g):
            first_iv, last_iv = eligible_ids[s_idx], eligible_ids[e_idx-1]
            if levels[last_iv+1] - levels[first_iv] >= 4*h:
                keep[s_idx:e_idx] = True
        eligible_ids = eligible_ids[keep]
    prior_breaks = -1
    for interval in eligible_ids:
        audit.checkpoint()
        if pending is not None and breaks[interval] != prior_breaks:
            regions.append(pending)
            pending = None
        prior_breaks = breaks[interval]
        bottom, top = levels[interval:interval+2]
        height = middle[interval]
        geometry = section(mesh, height)
        if geometry.is_empty:
            if pending is not None:
                regions.append(pending)
                pending = None
            if leading_only:
                break
            continue
        if pending is not None and _same_section(pending.section, geometry, 4*tolerance):
            pending.top = float(top)
        else:
            if pending is not None:
                regions.append(pending)
                if leading_only:
                    pending = None
                    break
            pending = HomogeneousRegion(float(bottom), float(top), float(height),
                                        geometry, 4*tolerance, -1, -1)
    if pending is not None:
        regions.append(pending)
    result = []
    for region in regions:
        if region.top-region.bottom < 4*h:
            continue
        active = (low < region.top-tolerance) & (high > region.bottom+tolerance)
        if np.any(is_lateral[active & (high-low > 2*tolerance)]):
            continue
        # Every side triangle is contained in a narrow strip around its longest
        # projected edge. Compute those endpoints lazily only for active faces.
        active_ids = np.flatnonzero(active)
        if len(active_ids):
            af = faces[active_ids]
            axy = verts[af, :2]
            ad = np.roll(axy, -1, axis=1) - axy
            longest = np.einsum('ijk,ijk->ij', ad, ad).argmax(axis=1)
            row_idx = np.arange(len(active_ids))
            edge_starts = axy[row_idx, longest]
            edge_ends = np.roll(axy, -1, axis=1)[row_idx, longest]
            segments = np.stack((edge_starts, edge_ends), axis=1).tolist()
        else:
            segments = []
        outline = region.section.boundary.buffer(3*tolerance)
        if not outline.covers(MultiLineString(segments)):
            continue
        # Horizontal internal faces can introduce a shelf or a hidden cavity.
        horizontal = (high-low <= 2*tolerance) & (low > region.bottom+tolerance) & (high < region.top-tolerance)
        if horizontal.any():
            hxy = verts[faces[horizontal], :2]
            if any(not outline.covers(Polygon(triangle)) for triangle in hxy):
                continue
        # Include only full layers contained by the region. Entry/exit layers
        # remain ordinary planning boundaries.
        region.first_layer = int(np.ceil((region.bottom-base+tolerance)/h))
        region.last_layer = int(np.floor((region.top-base-tolerance)/h))-1
        if settings.hollow:
            # A constant outline only implies a constant hollow shell when
            # both cap-depth neighbors also stay inside the certified slab.
            cap_layers = settings.hollow_cap_thickness/h
            region.first_layer = max(region.first_layer, int(np.ceil(
                (region.bottom+tolerance-base)/h + cap_layers-.5)))
            region.last_layer = min(region.last_layer, int(np.floor(
                (region.top-tolerance-base)/h - cap_layers-.5)))
        elif settings.infill != 1:
            region.first_layer += settings.solid_layers
            region.last_layer -= settings.solid_layers
        elif settings.instruction_shortcut_version >= 7:
            # Centered, fully dense layers may touch a certified slab boundary.
            # Snap arithmetic roundoff only, never a physically partial layer.
            roundoff = layer_roundoff(base, mesh.bounds[1, 2], h)
            region.first_layer = max(1, int(np.ceil((region.bottom-base-roundoff)/h)))
            region.last_layer = int(np.floor((region.top-base+roundoff)/h))-1
        if region.last_layer-region.first_layer >= 3:
            result.append(region)
    audit.emit("homogeneity", "Checked constant-section regions inside the chunk",
               data={"vertex_planes": len(levels), "regions": [r.record() for r in result],
                     'printing_axis': 'chunk-local Z (attachment-frame primary build axis)',
                     'criterion': 'equivalent complete mathematical cross-sections normal to the printing axis',
                     "proof": "all vertex-height intervals, polygon islands and holes, full projected side edges, internal horizontal faces"})
    return result


def region_at(regions, height):
    return next((r for r in regions if r.bottom+r.tolerance < height < r.top-r.tolerance), None)


def layer_roundoff(low, high, h):
    """Floating-point arithmetic allowance, not a geometry tolerance."""
    return 32*np.finfo(float).eps*max(1., abs(low), abs(high), abs(h))


def layer_planes(low, high, h, inset):
    """Return layer count and an interior upper sampling limit.

    Use extent-relative arithmetic roundoff so translating a mesh cannot
    inflate the tolerance enough to absorb a genuine partial layer.
    """
    span = high-low
    nearest = int(round(span/h))
    if nearest > 0 and abs(span-nearest*h) <= layer_roundoff(0.,span,h):
        count = nearest
    else:
        count = max(1,int(np.ceil(span/h)))
    bottom = low+(count-1)*h
    cap = high-min(inset,(high-bottom)*.25)
    if cap == high:
        cap = np.nextafter(high,bottom)
    if not bottom < cap < high:
        from .audit import PlanningError
        raise PlanningError('LAYER_PLANE_PRECISION',
                            'The terminal layer has no resolved interior section at this coordinate precision.',
                            phase='geometry_preparation',machine_printability='undetermined',
                            bottom=float(bottom),top=float(high),layer_count=count)
    return count,cap


def leading_region(mesh, settings, audit):
    """Immediate bounded proof of the leading constant-section slab."""
    regions = homogeneous_regions(mesh, settings, audit, leading_only=True)
    low = float(mesh.bounds[0, 2])
    return [r for r in regions if abs(r.bottom-low) <= layer_roundoff(low, r.top, settings.layer_height)]


def covers_whole_chunk(chunk, settings):
    if not getattr(chunk, "homogeneity", None):
        return False
    low, high = chunk.mesh.bounds[:, 2]
    eps = layer_roundoff(low, high, settings.layer_height)
    return any(abs(r.bottom-low)<=eps and abs(r.top-high)<=eps for r in chunk.homogeneity)


def merge_adoption(existing, discovered, next_layer):
    """Retain existing canonical sections and add only disjoint future slabs."""
    from dataclasses import replace
    result = list(existing)
    for r in discovered:
        if any(r.bottom < e.top and r.top > e.bottom for e in existing):
            continue
        candidate = replace(r, first_layer=max(r.first_layer, next_layer))
        if candidate.last_layer-candidate.first_layer >= 3:
            result.append(candidate)
    return sorted(result, key=lambda r: (r.bottom,r.top))
