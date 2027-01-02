from __future__ import annotations

from .performance import timed

import re
import subprocess
import tempfile
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from pathlib import Path
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from shapely.geometry import LineString
from shapely.geometry import GeometryCollection

from .audit import PlanningError
from .geometry import allowed_path, polygons, section
from .math3d import PATH_POSITION_EPSILON, resample


@dataclass
class PathSegment:
    points: np.ndarray
    layer: int
    role: str
    height: float
    extrusion: np.ndarray | None = None
    thickness: float | None = None
    arc: dict | None = None
    widths: np.ndarray | None = None
    # Signed in-plane direction in which preceding raster rows were deposited.
    # Only set where this solid row crosses a cavity in the previous section.
    front: tuple[float, float] | None = None
    # Proven axis of a periodic radial chart, in chunk-local coordinates.
    annular_axis: tuple[float, float, float] | None = None


def _lines(g):
    if g.is_empty:
        return []
    if g.geom_type in ("LineString", "LinearRing"):
        return [g]
    return [line for child in getattr(g, "geoms", []) for line in _lines(child)]


def hide_seam(ring_xy, reference=None):
    """Rotate a closed 2D ring's start vertex to the sharpest interior concave corner.

    Preserves every vertex coordinate, edge order, and winding orientation.
    Ties break by distance to `reference` (when supplied), reducing travel moves
    and keeping seams tucked inside internal corners.
    """
    pts = np.asarray(ring_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 5:
        return pts
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-8:
        return pts
    v = pts[:-1]
    n = len(v)
    prev_v = np.roll(v, 1, axis=0)
    next_v = np.roll(v, -1, axis=0)
    e_in = v - prev_v
    e_out = next_v - v
    len_in = np.linalg.norm(e_in, axis=1)
    len_out = np.linalg.norm(e_out, axis=1)
    valid = (len_in > 1e-9) & (len_out > 1e-9)
    if not valid.any():
        return pts
    u_in = np.zeros_like(e_in)
    u_out = np.zeros_like(e_out)
    u_in[valid] = e_in[valid] / len_in[valid, None]
    u_out[valid] = e_out[valid] / len_out[valid, None]
    # Signed area > 0 means CCW outer ring (concave = right turn, cross < 0).
    # Signed area < 0 means CW hole ring (concave = left turn, cross > 0).
    signed_area = 0.5 * float(np.sum(v[:, 0] * next_v[:, 1] - next_v[:, 0] * v[:, 1]))
    orient = 1.0 if signed_area >= 0.0 else -1.0
    cross = (u_in[:, 0] * u_out[:, 1] - u_in[:, 1] * u_out[:, 0]) * orient
    dot = np.einsum("ij,ij->i", u_in, u_out)
    concave = valid & (cross < -1e-6)
    # Prefer concave corners (tier 0) with smallest dot (sharpest reversal);
    # otherwise prefer sharpest convex corner (tier 1) or closest to reference.
    if reference is not None:
        ref = np.asarray(reference[:2], dtype=float)
        dists = np.linalg.norm(v - ref, axis=1)
    else:
        dists = np.zeros(n, dtype=float)
    best = min(
        range(n),
        key=lambda i: (
            0 if concave[i] else 1,
            round(float(dot[i]), 6) if valid[i] else 2.0,
            float(dists[i]),
            i,
        ),
    )
    if best == 0:
        return pts
    rotated = np.empty_like(pts)
    rotated[:-1] = np.roll(v, -best, axis=0)
    rotated[-1] = rotated[0]
    return rotated


def bridge_span_direction(roof_geometry):
    """Estimate shortest-span unit direction across an overhang roof region.

    Uses the minimum-area rotated bounding rectangle so bridge rasters can run
    directly between opposing anchor walls instead of blindly using 0/90 deg.
    """
    if roof_geometry is None or roof_geometry.is_empty:
        return None
    polys = polygons(roof_geometry)
    if not polys:
        return None
    target = max(polys, key=lambda p: p.area)
    if target.area <= PATH_POSITION_EPSILON ** 2:
        return None
    rect = target.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    coords = np.asarray(rect.exterior.coords, dtype=float)
    if len(coords) < 5:
        return None
    e0 = coords[1] - coords[0]
    e1 = coords[2] - coords[1]
    l0 = float(np.linalg.norm(e0))
    l1 = float(np.linalg.norm(e1))
    if min(l0, l1) <= PATH_POSITION_EPSILON:
        return None
    vec = e0 / l0 if l0 <= l1 else e1 / l1
    return (float(vec[0]), float(vec[1]))


def _optimize_tier_tsp(group, previous):
    """Open-endpoint reversal + bounded 2-opt within one immutable ordering tier.

    Only reverses open infill/solid segments with front=None so directed closing
    bridges and wall loops keep their exact orientation. Never crosses tier
    boundaries (walls, deferred_walls, closing_order remain strictly intact).
    """
    n = len(group)
    if n <= 1:
        return group
    ordered = list(group)
    reversible = [p.role in ("infill", "solid") and p.front is None and len(p.points) >= 2 for p in ordered]
    # Greedy pass with optional endpoint reversal when entering from previous.
    cur = previous
    for i in range(n):
        if cur is not None and reversible[i]:
            p = ordered[i]
            d_fwd = float(np.linalg.norm(p.points[0] - cur))
            d_rev = float(np.linalg.norm(p.points[-1] - cur))
            if d_rev + 1e-9 < d_fwd:
                ordered[i] = replace(p, points=p.points[::-1].copy(),
                                     widths=None if p.widths is None else p.widths[::-1].copy())
        cur = ordered[i].points[-1]
    # Bounded 2-opt for open non-directed fill tiers (no reversal of fixed loops).
    if 3 <= n <= 256 and all(reversible):
        for _ in range(3):
            improved = False
            for i in range(n - 2):
                p_prev = previous if i == 0 else ordered[i - 1].points[-1]
                for j in range(i + 1, n - 1):
                    a_start = ordered[i].points[0]
                    b_end = ordered[j].points[-1]
                    c_start = ordered[j + 1].points[0]
                    if p_prev is None:
                        old_cost = float(np.linalg.norm(c_start - b_end))
                        new_cost = float(np.linalg.norm(c_start - a_start))
                    else:
                        old_cost = (float(np.linalg.norm(a_start - p_prev))
                                    + float(np.linalg.norm(c_start - b_end)))
                        new_cost = (float(np.linalg.norm(b_end - p_prev))
                                    + float(np.linalg.norm(c_start - a_start)))
                    if new_cost + 1e-6 < old_cost:
                        seg = [replace(p, points=p.points[::-1].copy(),
                                       widths=None if p.widths is None else p.widths[::-1].copy())
                               for p in reversed(ordered[i:j + 1])]
                        ordered[i:j + 1] = seg
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
    return ordered


@timed("contours.path_order")
def _ordered_paths(paths, previous, deferred_walls, closing_order, advancing, front_axis, *, allow_tsp=False):
    """Stable nearest-start selection inside immutable lexicographic tiers.

    The first two ordering keys never depend on the previous endpoint. Sort
    them once, then search only the active tier using packed start coordinates.
    Keep the original scalar norm for near ties, preserving the old tie rule.
    When `allow_tsp=True`, reverses open non-directed fill segments and runs
    bounded 2-opt inside each tier without crossing wall/support boundaries.
    """
    tiers = {}
    for path in paths:
        key = (2 if id(path) in deferred_walls else int(path.role != 'wall'),
               closing_order.get(id(path), path.points[0, front_axis])
               if advancing and path.role == 'solid' else -deferred_walls.get(id(path), 0.))
        tiers.setdefault(key, []).append(path)
    for key in sorted(tiers):
        group = tiers[key]
        if allow_tsp:
            tier_start_prev = previous
            tier_out = []
            starts = np.asarray([path.points[0] for path in group])
            ends = np.asarray([path.points[-1] for path in group])
            can_rev = np.asarray([path.role in ("infill", "solid") and path.front is None and len(path.points) >= 2
                                  for path in group], dtype=bool)
            active = np.arange(len(group))
            while len(active):
                if previous is None or len(active) == 1:
                    index = 0
                else:
                    d0 = np.linalg.norm(starts[active] - previous, axis=1)
                    d1 = np.where(can_rev[active], np.linalg.norm(ends[active] - previous, axis=1), np.inf)
                    distances = np.minimum(d0, d1)
                    index = int(np.argmin(distances))
                chosen_idx = int(active[index])
                path = group[chosen_idx]
                if previous is not None and can_rev[chosen_idx]:
                    if float(np.linalg.norm(path.points[-1] - previous)) + 1e-9 < float(np.linalg.norm(path.points[0] - previous)):
                        path = replace(path, points=path.points[::-1].copy(),
                                       widths=None if path.widths is None else path.widths[::-1].copy())
                active = np.delete(active, index)
                previous = path.points[-1]
                tier_out.append(path)
            tier_out = _optimize_tier_tsp(tier_out, tier_start_prev)
            for path in tier_out:
                previous = path.points[-1]
                yield path
            continue
        starts = np.asarray([path.points[0] for path in group])
        active = np.arange(len(group))
        while len(active):
            if previous is None or len(active)==1:
                index = 0
            else:
                distances = np.linalg.norm(starts[active]-previous,axis=1)
                best = distances.min()
                if not np.isfinite(best):
                    index = min(range(len(active)),key=lambda j: (np.linalg.norm(starts[active[j]]-previous),j))
                else:
                    tied = np.flatnonzero(np.abs(distances-best)<=1e-12*max(1.,best))
                    index = int(tied[0]) if len(tied)==1 else min(tied,key=lambda j: (np.linalg.norm(starts[active[j]]-previous),j))
            path = group[active[index]]
            active = np.delete(active,index)
            previous = path.points[-1]
            yield path


def _section_levels(mesh):
    """Certify constant cross sections between consecutive mesh vertex heights."""
    from trimesh.constants import tol

    if not mesh.is_volume or not np.all(mesh.nondegenerate_faces()):
        return None
    triangles = mesh.triangles
    z = triangles[:, :, 2]
    horizontal = z.min(axis=1) == z.max(axis=1)
    xy = triangles[:, :, :2]
    vertical = (xy == np.roll(xy, 1, axis=1)).all(axis=2).any(axis=1)
    if not np.all(horizontal | vertical):
        return None
    # Trimesh treats points within tol.merge of a plane as on the plane.
    return np.unique(mesh.vertices[:, 2]), tol.merge


def _section_height(height, certificate):
    if certificate is not None:
        levels, tolerance = certificate
        i = np.searchsorted(levels, height)
        if 0 < i < len(levels):
            low, high = levels[i-1:i+1]
            if min(height-low, high-height) > tolerance:
                return float(low+(high-low)/2)
    return height


def _layer_copy(paths, layer, z):
    for path in paths:
        points = path.points.copy()
        points[:, 2] = z
        yield replace(path, points=points, layer=layer, height=z,
                      widths=None if path.widths is None else path.widths.copy())


def _closing_row_order(paths, axis, substrate, width, audit, max_bridge_span=None):
    """Advance rows from either rim according to their available contact intervals."""
    rows = sorted((p for p in paths if p.role == 'solid'),
                  key=lambda p: p.points[0, axis])
    stations = [p.points[0, axis] for p in rows]
    along = 1-axis
    extents = [tuple(sorted(p.points[[0,-1], along])) for p in rows]
    contacts = []
    sides = [[[], []] for _ in rows]
    for path in rows:
        line = LineString(path.points[[0,-1], :2])
        contacts.append([tuple(sorted(np.asarray(piece.coords)[[0,-1], along]))
                         for piece in _lines(substrate.intersection(line))])

    def gaps(index, side):
        low, high = extents[index]
        cursor = low
        uncovered = []
        start_gap = 0.
        for a, b in sorted(contacts[index]+sides[index][side]):
            if b < cursor or a > high:
                continue
            gap = max(0., a-cursor)
            if gap and cursor <= low + 1e-9:
                start_gap = gap
            uncovered.append(gap)
            cursor = max(cursor, b)
        end_gap = max(0., high-cursor)
        uncovered.append(end_gap)
        ends_covered = start_gap <= 1e-9 and end_gap <= 1e-9
        largest = max(uncovered, default=0.)
        printable = ends_covered and (max_bridge_span is None
                                      or largest <= max_bridge_span + 1e-9)
        return (0 if printable else 1), round(largest, 9), round(sum(uncovered), 9)

    queue, order = [], {}
    generation = [0]*len(rows)
    def update(i):
        score, side = min((gaps(i, s), s) for s in (0, 1))
        generation[i] += 1
        heappush(queue, (*score, i, generation[i], side))
    for i in range(len(rows)):
        update(i)
    while queue:
        audit.checkpoint()
        _, _, _, i, version, side = heappop(queue)
        if generation[i] != version or id(rows[i]) in order:
            continue
        path = rows[i]
        order[id(path)] = len(order)
        if path.front is not None:
            sign = 1. if side == 0 else -1.
            path.front = (sign, 0.) if axis == 0 else (0., sign)
        left = bisect_left(stations, stations[i]-width-1e-9)
        right = bisect_right(stations, stations[i]+width+1e-9)
        lo, hi = extents[i]
        for j in range(left, right):
            if (id(rows[j]) in order or abs(stations[i]-stations[j]) < 1e-9
                    or hi < extents[j][0] or lo > extents[j][1]):
                continue
            sides[j][int(stations[i]>stations[j])].append((lo, hi))
            update(j)
    return order


@timed('contours.conventional')
def conventional_paths(mesh, settings, audit, centered_sections=False, homogeneous=(), control=None,
                       internal_bottom=False, internal_top=False, layer_offset=0, skin_context=None,
                       adaptive_gaps=None, preformed_shell=False, allow_section_interpolation=True):
    """Planar perimeters and clipped alternating infill, in a chunk's local frame."""
    h, width, walls = settings.layer_height, settings.deposition_line_width, settings.perimeter_count
    gap_settings = settings if width == settings.line_width else settings.model_copy(update={'line_width': width})
    # Gap coverage is independent of where a section is sampled. Rotation-field
    # domains use top sections but still need narrow attachment ribs deposited
    # before a later full-width perimeter can have actual material underneath.
    fill_gaps=centered_sections if adaptive_gaps is None else adaptive_gaps
    low, high = mesh.bounds[:, 2]
    from .homogeneity import layer_planes
    count,terminal_cap = layer_planes(low,high,h,1e-6)
    previous = None
    # The same neighbouring planes are queried for every island's solid skin.
    # Cache exact plane values within this immutable chunk, with bounded memory.
    cache_layers = 2*max(settings.solid_layers, 1)+8
    interpolate = (settings.fast_slicing and settings.instruction_shortcut_version >= 8
                   and centered_sections and allow_section_interpolation)
    # Certified constant-section meshes already have an exact-order shortcut.
    # Do not change their ring anchor or raster ordering by rebuilding an
    # equivalent polygon with a different traversal. The motion coalescer
    # remains available independently of this section extraction decision.
    if interpolate and _section_levels(mesh) is not None:
        interpolate = False
    if interpolate:
        from .section_interpolation import SectionInterpolator
        section_source = SectionInterpolator(mesh, audit)
    else:
        from .geometry import HorizontalSections
        section_source = HorizontalSections(mesh)
    section_at = lru_cache(maxsize=cache_layers)(section_source)
    context_at = (lru_cache(maxsize=cache_layers)(lambda z: section(skin_context,z))
                  if skin_context is not None else None)
    # Preserve midpoint sampling only for prefixes saved by the original shortcut.
    certificate = _section_levels(mesh) if settings.fast_slicing and settings.layer_section_version == 1 else None
    templates = {}

    def sample(height):
        if homogeneous:
            from .homogeneity import region_at
            region = region_at(homogeneous, height)
            if region is not None:
                return region.section
        return section_at(_section_height(float(height), certificate))

    @lru_cache(maxsize=3)
    def shell_at(height):
        from .hollow import hollow_section
        outer = sample(height)
        shell = hollow_section(
            outer, sample_z=height, bounds=(low, high), section_at=section_at,
            wall_thickness=settings.hollow_wall_thickness, cap_thickness=settings.hollow_cap_thickness,
            internal_bottom=internal_bottom, internal_top=internal_top, context_at=context_at,
            context_bounds=(skin_context.bounds[:, 2] if skin_context is not None else None))
        return shell, outer.difference(shell)

    effective_shells = effective_outers = effective_cavities = None
    if settings.hollow and not preformed_shell:
        from .hollow import brace_hollow_shells
        outer_layers, shell_layers = [], []
        for index in range(count):
            audit.checkpoint()
            layer_z = min(low+(index+1)*h, terminal_cap)
            layer_thickness = min(h, high-(low+index*h))
            layer_sample = (low+index*h+layer_thickness/2
                            if centered_sections else layer_z)
            outer_layer = sample(float(layer_sample))
            outer_layers.append(outer_layer)
            if outer_layer.is_empty:
                shell_layers.append(outer_layer)
            else:
                shell_layer, _ = shell_at(float(layer_sample))
                shell_layers.append(shell_layer)
        reach = (h*np.tan(np.deg2rad(settings.max_overhang))
                 + min(.03, h*.05))
        effective_shells, added_columns = brace_hollow_shells(
            outer_layers, shell_layers, reach=reach)
        effective_outers = outer_layers
        effective_cavities = [outer.difference(shell) if not outer.is_empty else outer
                              for outer, shell in zip(outer_layers, effective_shells)]
        for column in added_columns:
            audit.emit("hollow_support", "Added internal support column beneath isolated hollow-shell component",
                       data={**column, "span_layers": [min(column["layers"]), max(column["layers"])],
                             "reach_mm": reach})

    layer = -1
    while layer+1 < count:
        layer = max(layer+1, control.next_layer if control is not None else 0)
        if layer >= count:
            break
        if control is not None and control.previous is not None:
            previous, control.previous = control.previous, None
        audit.checkpoint()
        # Top-of-layer placement, intersect epsilon below the solid's last face.
        z = min(low+(layer+1)*h, terminal_cap)
        thickness=min(h,high-(low+layer*h))
        sample_z=low+layer*h+thickness/2 if centered_sections else z
        if (centered_sections and homogeneous
                and settings.instruction_shortcut_version >= 7
                and not settings.hollow and settings.infill == 1):
            from .homogeneity import layer_roundoff, region_at
            eps=layer_roundoff(low, high, h)
            if (abs(thickness-h)<=eps and low+(layer+1)*h<=high+eps
                    and region_at(homogeneous, sample_z) is not None):
                # Full-height terminal layers use interior section sampling.
                thickness=h
                z=low+(layer+1)*h
        representative_z = _section_height(float(sample_z), certificate)
        if effective_shells is not None:
            geometry = effective_shells[layer]
            source_section_area = float(effective_outers[layer].area)
        else:
            geometry = sample(sample_z)
            source_section_area = float(geometry.area)
        roof = GeometryCollection()
        cavity = GeometryCollection()
        if settings.hollow and not preformed_shell and not geometry.is_empty:
            if effective_shells is not None:
                if layer:
                    prior_shell = effective_shells[layer-1]
                    cavity = effective_cavities[layer-1]
                    if not cavity.is_empty:
                        roof = geometry.intersection(cavity)
            else:
                geometry, _ = shell_at(float(sample_z))
                if layer:
                    prior_z = low+(layer-.5)*h if centered_sections else low+layer*h
                    prior_shell, cavity = shell_at(float(prior_z))
                    if not cavity.is_empty:
                        roof = geometry.intersection(cavity)
        if geometry.is_empty:
            continue
        if homogeneous and settings.instruction_shortcut_version >= 3:
            from .homogeneity import region_at
            if region_at(homogeneous, sample_z) is not None:
                # A canonical per-layer anchor makes path order a function of
                # this complete section and parity, independent of arrival.
                previous = None
        audit.emit("section", f"Layer {layer+1}/{count}: {len(polygons(geometry))} region(s)", data={"layer": layer, "height": z, "sample_height":sample_z,"centered_section":centered_sections,"representative_height":representative_z,"area": geometry.area,
                  "hollow": settings.hollow, "removed_cavity_area":
                  max(0.0, source_section_area-float(geometry.area))}, math={"plane": [0, 0, 1, -representative_z], "operation": "triangle-plane intersection; nested rings use even-odd fill; command bead top at layer height"})
        solid = ((not internal_bottom and layer < settings.solid_layers)
                 or (not internal_top and layer >= count-settings.solid_layers))
        # Hollow mode changes the mathematical cross-section, not merely the
        # fill percentage. All remaining shell material is fully deposited.
        density = 1.0 if settings.hollow or solid else settings.infill
        check_skin = (not settings.hollow and not solid and bool(settings.solid_layers)
                      and not (homogeneous and settings.infill == 1))

        def skin_neighbors():
            dz = settings.solid_layers*h
            if context_at is not None:
                bottom,top=skin_context.bounds[:,2]
                return (context_at(float(min(sample_z+dz,top-1e-6))),
                        context_at(float(max(sample_z-dz,bottom+1e-6))))
            return (sample(min(sample_z+dz, terminal_cap)), sample(max(sample_z-dz, low+1e-6)))

        parity = (layer+layer_offset) % 2
        key = (density, check_skin, geometry.wkb) if settings.fast_slicing else None
        if key is not None and len(key[2]) > 1_000_000:
            key = None
        cached = templates.get(parity)
        neighbors = None
        reused = False
        if key is not None and cached is not None and key == cached[0]:
            _, source_layer, source_z, source_neighbors, template = cached
            neighbors = skin_neighbors() if source_neighbors else ()
            if tuple(neighbor.wkb for neighbor in neighbors) == source_neighbors:
                paths = list(_layer_copy(template, layer, z))
                reused = True
                audit.emit("layer_reuse", "Reused verified layer geometry",
                           data={"layer": layer, "source_layer": source_layer, "translation_mm": [0., 0., z-source_z]})
        if not reused:
            through_solid = None
            paths = []
            roof_front_axis = None
            raster_rows_count = raster_spans_count = 0
            for poly in polygons(geometry):
                poly_start=len(paths)
                intended_solid=poly.difference(poly.buffer(-width*walls,join_style='mitre'))
                for wall in range(walls):
                    inset = poly.buffer(-width*(wall+0.5), join_style="mitre")
                    for p in polygons(inset):
                        for ring in [p.exterior, *p.interiors]:
                            ring_xy = np.asarray(ring.coords)
                            if getattr(settings, 'seam_hiding', False) and not homogeneous:
                                ring_xy = hide_seam(ring_xy, previous)
                            points = np.column_stack((ring_xy, np.full(len(ring_xy), z)))
                            paths.append(PathSegment(resample(points, settings.segment_length), layer, "wall", z))
                # Let infill bond to the inner perimeter. The old positive inset
                # deliberately left an air seam even for a fully dense layer.
                modern_fill = settings.fill_layout_version >= 2
                wall_offset = walls-.05 if modern_fill else walls+.2
                interior = poly.buffer(-width*wall_offset, join_style="mitre")
                # A narrow cavity wall is covered by its paired perimeters;
                # do not generate sub-bead-width zigzags inside it.
                if interior.is_empty or (settings.hollow and interior.buffer(-width*0.5).is_empty):
                    if settings.adaptive_gap_fill and fill_gaps:
                        from .gap_fill import gap_paths
                        for xy,widths in gap_paths(poly,paths[poly_start:],gap_settings,audit):
                            paths.append(PathSegment(np.c_[xy,np.full(len(xy),z)],layer,'wall',z,widths=widths))
                    continue
                # Local upper/lower surfaces also receive solid skin on terraces.
                if check_skin and through_solid is None:
                    neighbors = neighbors or skin_neighbors()
                    through_solid = neighbors[0].intersection(neighbors[1])
                skin = None if through_solid is None else interior.difference(through_solid)
                regions = [(interior if skin is None else interior.difference(skin), density)]
                if skin is not None and not skin.is_empty:
                    regions.append((skin, 1.0))
                for region, fill in regions:
                    if fill==1.:intended_solid=intended_solid.union(region)
                    if region.is_empty or fill <= 0:
                        continue
                    xmin, ymin, xmax, ymax = region.bounds
                    spacing = width/fill
                    horizontal = parity == 0
                    if (fill == 1.0 and not roof.is_empty and roof.area > PATH_POSITION_EPSILON**2
                            and getattr(settings, 'optimize_bridge_angle', False)):
                        span_dir = bridge_span_direction(roof)
                        if span_dir is not None:
                            horizontal = abs(span_dir[0]) >= abs(span_dir[1])
                            roof_front_axis = 1 if horizontal else 0
                            audit.emit("bridge_angle", "Aligned closing bridge rows to shortest overhang span",
                                       level="DEBUG", data={"layer": layer, "span_dir": list(span_dir),
                                                            "horizontal": horizontal})
                    start, stop = (ymin, ymax) if horizontal else (xmin, xmax)
                    if modern_fill and fill == 1:
                        rows = max(1, int(np.ceil((stop-start)/width)))
                        spacing = (stop-start)/rows
                        centers = start+(np.arange(rows)+.5)*spacing
                    else:
                        centers = np.arange(start+spacing/2, stop, spacing)
                    if interpolate:
                        from .section_interpolation import raster_rows
                        spans = raster_rows(region, centers, horizontal, audit=audit)
                        raster_rows_count += len(spans)
                        raster_spans_count += sum(map(len, spans))
                        rows = ([(xy,float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())) for xy in row] for row in spans)
                    else:
                        rows = ([(np.asarray(piece.coords),piece.length) for piece in _lines(
                            (LineString([(xmin-1, v), (xmax+1, v)]) if horizontal else
                             LineString([(v, ymin-1), (v, ymax+1)])).intersection(region))] for v in centers)
                    for i, row in enumerate(rows):
                        for xy,length in row:
                            if length < PATH_POSITION_EPSILON:
                                audit.emit("degenerate_path", "Ignored a roundoff-sized clipped fill line", level="DEBUG",
                                           data={"layer": layer, "role": "solid" if fill == 1 else "infill", "source_length_mm": length,
                                                 "position_epsilon_mm": PATH_POSITION_EPSILON},
                                           math={"coordinates": xy})
                                continue
                            if i % 2:
                                xy = xy[::-1]
                            points = np.column_stack((xy, np.full(len(xy), z)))
                            paths.append(PathSegment(resample(points, settings.segment_length), layer, "solid" if fill == 1 else "infill", z))
                if settings.adaptive_gap_fill and fill_gaps:
                    from .gap_fill import gap_paths
                    for xy,widths in gap_paths(intended_solid,paths[poly_start:],gap_settings,audit):
                        paths.append(PathSegment(np.c_[xy,np.full(len(xy),z)],layer,'wall',z,widths=widths))
            if interpolate and raster_rows_count:
                audit.emit('shortcut_raster_interpolation', 'Interpolated closed-domain fill rows without crossing holes',
                           level='DEBUG', data={'layer':layer,'rows':raster_rows_count,'intervals':raster_spans_count,
                                               'holes':sum(len(p.interiors) for p in polygons(geometry))})
            if key is not None and roof_front_axis is None and sum(len(path.points) for path in paths) <= 100_000:
                neighbor_wkb = tuple(neighbor.wkb for neighbor in neighbors or ())
                if len(key[2])+sum(map(len, neighbor_wkb)) <= 1_000_000:
                    templates[parity] = (key, layer, z, neighbor_wkb, list(_layer_copy(paths, layer, z)))
        audit.emit("layer_paths", "Layer boundaries and fill prepared", data={"layer": layer, "hollow":settings.hollow,
                   "walls": sum(p.role == "wall" for p in paths), "solid_paths": sum(p.role == "solid" for p in paths),
                   "infill_paths": sum(p.role == "infill" for p in paths), "section_area": geometry.area})
        # Boundaries first, then nearest endpoints within each role. Previously
        # nearby fill interrupted walls, making partial layers look shell-less.
        # Advance from the rim across a newly closing opening. A nearest-end
        # choice can jump over intervening rows, removing their side support.
        front_axis = (roof_front_axis if (not reused and roof_front_axis is not None)
                      else (1 if parity == 0 else 0))
        advancing = roof.area > PATH_POSITION_EPSILON**2
        deferred_walls = {}
        closing_order = {}
        if advancing:
            front = (0., 1.) if front_axis == 1 else (1., 0.)
            if getattr(settings, 'optimize_bridge_angle', False):
                span_dir = bridge_span_direction(roof)
                if span_dir is not None:
                    # Pick the orthogonal raster axis closest to the shortest
                    # bridge span (minimizing unsupported overhang length without
                    # requiring tool tilt away from 0 deg).
                    chosen_axis = 0 if abs(span_dir[0]) >= abs(span_dir[1]) else 1
                    if chosen_axis != front_axis:
                        front_axis = chosen_axis
                        front = (0., 1.) if front_axis == 1 else (1., 0.)
                        audit.emit("bridge_angle", "Aligned closing bridge front to shortest overhang span",
                                   level="DEBUG", data={"layer": layer, "span_dir": list(span_dir),
                                                        "front_axis": front_axis})
            reach = thickness*np.tan(np.deg2rad(settings.max_overhang))
            beyond_rim = cavity.buffer(-reach)
            for path in paths:
                line = LineString(path.points[:, :2])
                if path.role == 'solid' and roof.intersection(line).length > PATH_POSITION_EPSILON:
                    path.front = front
                elif path.role == 'wall' and beyond_rim.intersection(line).length > PATH_POSITION_EPSILON:
                    # A terrace can introduce an interior rim entirely over
                    # air. Let the filling front reach it before closing it.
                    # Solid fill ends at the deepest perimeter. Deposit that
                    # perimeter first, then the shallower exposed boundaries.
                    deferred_walls[id(path)] = line.distance(geometry.boundary)
            if deferred_walls:
                closing_order = _closing_row_order(paths, front_axis, prior_shell.buffer(reach), width, audit,
                                                   settings.max_bridge_span)
        allow_tsp = bool(getattr(settings, 'tsp_path_ordering', False) and not homogeneous and not advancing)
        for path in _ordered_paths(paths, previous, deferred_walls, closing_order, advancing, front_axis,
                                   allow_tsp=allow_tsp):
            if control is not None and control.next_layer > layer:
                break
            path.thickness = thickness
            if path.widths is None and width != settings.line_width:
                path.widths = np.full(len(path.points)-1, width)
            previous = path.points[-1]
            yield path


def parse_gcode(text, spacing=2.0):
    """Read linear deposition moves; reject unsupported geometrical modal state.

    External start/end, heating, homing and travel are NOT passed through: the
    multi-axis planner regenerates all travel and extrusion state itself.
    """
    position, e, absolute, relative_e, feed, layer = np.zeros(3), 0.0, True, False, 1200.0, 0
    chain, amounts = [], []
    last_z = None
    def flush():
        nonlocal chain, amounts
        if len(chain) >= 2:
            p = PathSegment(np.asarray(chain), layer, "external", float(chain[-1][2]), np.asarray(amounts))
            chain, amounts = [], []
            return p
        chain, amounts = [], []
        return None
    for number, raw in enumerate(text.splitlines(), 1):
        line = re.sub(r"\([^)]*\)", "", raw.split(";", 1)[0]).strip().upper()
        words = [(a, float(b)) for a, b in re.findall(r"([A-Z])\s*([-+]?(?:\d*\.\d+|\d+\.?\d*))", line)]
        if not words:
            continue
        codes = [(a, int(b)) for a, b in words if a in "GM"]
        values = {a: b for a, b in words if a not in "GMN"}
        if ("G", 20) in codes or any(a == "G" and b in (2, 3, 5, 10, 53, 54, 55, 56, 57, 58, 59) for a, b in codes):
            raise PlanningError("EXTERNAL_GCODE_DIALECT", "External slicer must output millimetre linear moves without coordinate offsets/arcs", line=number, text=raw)
        if ("G", 90) in codes:
            absolute = True
        if ("G", 91) in codes:
            absolute = False
        if ("M", 82) in codes:
            relative_e = False
        if ("M", 83) in codes:
            relative_e = True
        if ("G", 92) in codes:
            if any(k in values for k in "XYZ"):
                raise PlanningError("EXTERNAL_COORDINATE_RESET", "XYZ G92 resets are unsupported; disable external start scripts", line=number)
            e = values.get("E", e)
            continue
        if not any(a == "G" and b in (0, 1) for a, b in codes):
            continue
        old = position.copy()
        for i, key in enumerate("XYZ"):
            if key in values:
                position[i] = values[key] if absolute else position[i]+values[key]
        de = values.get("E", 0) if relative_e else values.get("E", e)-e
        if "E" in values:
            e = e+de if relative_e else values["E"]
        feed = values.get("F", feed)
        if de <= 0 or np.linalg.norm(position-old) < 1e-9:
            item = flush()
            if item:
                yield item
            continue
        if last_z is not None and abs(position[2]-last_z) > 1e-6:
            item = flush()
            if item:
                yield item
            layer += 1
        last_z = position[2]
        samples = resample([old, position], spacing)
        if not chain:
            chain, amounts = [old.copy()], [0.0]
        chain.extend(samples[1:])
        amounts.extend([de/(len(samples)-1)]*(len(samples)-1))
    item = flush()
    if item:
        yield item


@timed('contours.external')
def external_paths(mesh, settings, audit):
    exe = allowed_path(settings.slicer_executable)
    if not exe.is_file():
        raise PlanningError("SLICER_MISSING", "Select an installed slicer executable")
    profile = allowed_path(settings.slicer_profile) if settings.slicer_profile else None
    if profile is None or not profile.is_file():
        raise PlanningError("PROFILE_MISSING", "External slicing requires an explicit printer/print profile")
    with tempfile.TemporaryDirectory(prefix="sn-slicer-") as directory:
        source, output = Path(directory)/"chunk.stl", Path(directory)/"chunk.gcode"
        mesh.export(source)
        if settings.backend == "prusa":
            command = [str(exe), "--load", str(profile), "--export-gcode", "--dont-arrange", "--layer-height", str(settings.layer_height), "--first-layer-height", str(settings.layer_height), "--skirts", "0", "--brim-width", "0", "--no-support-material", "--start-gcode", "", "--end-gcode", "", "--output", str(output), str(source)]
        else:
            command = [str(exe), "slice", "-j", str(profile), "-s", "machine_center_is_zero=true", "-s", "center_object=false", "-s", f"layer_height={settings.layer_height}", "-s", f"layer_height_0={settings.layer_height}", "-s", "adhesion_type=none", "-s", "support_enable=false", "-s", "machine_start_gcode=", "-s", "machine_end_gcode=", "-l", str(source), "-o", str(output)]
        audit.emit("external", f"Running {settings.backend}", data={"command": command})
        log_path = audit.directory / f"external-{time.time_ns()}.log"
        with log_path.open("w", encoding="utf-8") as log:
            flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, shell=False, creationflags=flags)
            start = time.monotonic()
            try:
                while process.poll() is None:
                    audit.checkpoint()
                    if time.monotonic()-start > settings.external_timeout:
                        raise PlanningError("SLICER_TIMEOUT", "External slicing timed out", log=str(log_path))
                    time.sleep(0.1)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        if process.returncode or not output.is_file():
            raise PlanningError("SLICER_FAILED", "External slicer did not produce a program", returncode=process.returncode, log=str(log_path))
        yield from parse_gcode(output.read_text(encoding="utf-8", errors="replace"), settings.segment_length)
