"""Cross-sectional construction of an enclosed hollow shell.

For a solid S with planar section A(z), each of the three cap samples must
contain the entire wall clearance around a removed point:
C(z) = intersection(erode_xy(A(u), t_wall) for u in [z-t_cap, z, z+t_cap]).
The printed section is H(z) = A(z) minus C(z).  We use set operations rather than
turning off infill, so the void is an actual hole in the generated path domain;
existing internal holes and nonconvex contours are preserved.  This is an
anisotropic shell (XY and Z thickness are independently configurable through
existing wall and solid-layer parameters), not a true Euclidean-distance offset.
"""
from __future__ import annotations

from functools import lru_cache
from math import ceil

from shapely.geometry import GeometryCollection

# A cavity is the area-bearing interior of the clearance intersection.  This
# opening radius removes zero-width needles and sub-resolution slivers that
# GEOS offsetting can leave along grazing boundaries; it is far below the
# chord tolerance and line width of every printable feature.
CAVITY_OPENING_MM = 0.01


def cavity_interior(cavity, *, opening=CAVITY_OPENING_MM):
    """Remove hairline needles and lower-dimensional parts from a cavity.

    Eroding the cap sections by the wall thickness and intersecting them is
    the set of centers of wall-clearance disks.  A mitre offset can retain a
    zero-width spike where two eroded boundaries touch (for example a strip
    exactly two wall thicknesses wide) or where cap sections graze a corner.
    Subtracting such a spike from the solid creates a hairline slit; the wall
    perimeter insets later amplify its mitre corners into long notches and
    unsupported wall loops.  Opening with CAVITY_OPENING_MM keeps only the
    regularized interior G & ((G - eps) + eps) and drops line and point
    parts, so every printable cavity changes by at most 0.01 mm at a corner.
    """
    if cavity.is_empty:
        return cavity
    eroded = cavity.buffer(-opening, join_style="mitre")
    if eroded.is_empty:
        return GeometryCollection()
    opened = eroded.buffer(opening, join_style="mitre")
    return cavity.intersection(opened)


def hollow_section(outer, *, sample_z, bounds, section_at, wall_thickness,
                   cap_thickness, internal_bottom=False, internal_top=False,
                   context_at=None, context_bounds=None):
    """Return the printable polygonal shell without fabricating cut-face caps.

    section_at is the same exact/section sampler used for normal printing;
    context_at optionally describes the larger uncut mesh for staged core cuts.
    """
    if outer.is_empty:
        return outer
    inset = outer.buffer(-wall_thickness, join_style='mitre')
    if inset.is_empty:
        return outer
    low, high = map(float, bounds)
    context_low, context_high = ((low, high) if context_bounds is None
                                  else map(float, context_bounds))

    def neighbor(step):
        height = float(sample_z + step*cap_thickness)
        if context_at is not None:
            if height < context_low or height > context_high:
                return GeometryCollection()
            return context_at(max(context_low+1e-7, min(context_high-1e-7, height)))
        if height < low or height > high:
            # Chunk decomposition may introduce virtual section boundaries.
            # They are not exterior faces and must not create artificial lids.
            if (step < 0 and internal_bottom) or (step > 0 and internal_top):
                return outer
            return GeometryCollection()
        return section_at(max(low+1e-7, min(high-1e-7, height)))

    others = [neighbor(-1), neighbor(+1)]
    cavity = inset.intersection(others[0]).intersection(others[1])
    for adjacent in others:
        if cavity.is_empty:
            return outer
        # Preserve the footprint of a narrowing or widening wall through its
        # junction. An un-eroded cap sample can leave a wall sitting on air.
        if not adjacent.equals(outer):
            clearance = adjacent.buffer(-wall_thickness, join_style='mitre')
            if not clearance.covers(cavity):
                cavity = cavity.intersection(clearance)
    cavity = cavity_interior(cavity)
    if cavity.is_empty:
        return outer
    # Do not tunnel a much smaller cavity through a solid transition layer.
    # At a base-to-smaller-feature junction (or a roof closing over a large
    # cavity below a smaller feature), the upper feature's hollow core is tiny
    # relative to the wall-clearance area available in the lower section.  A
    # new hole through this solid roof creates rounded-corner fill tips that
    # cannot start from the supported substrate.  Keep this transition solid;
    # the smaller feature starts to hollow again one cap thickness above its
    # base, with a solid floor of the configured cap thickness inside it.
    lower = others[0]
    if not lower.is_empty:
        lower_capacity = lower.buffer(-wall_thickness, join_style='mitre')
        if (not lower_capacity.is_empty
                and cavity.area < 0.05 * lower_capacity.area):
            return outer
    from shapely.ops import unary_union
    from .geometry import polygons
    # A cavity narrower than the configured wall thickness cannot hold a
    # meaningful void between two walls.  Keeping it would create a thin
    # internal tunnel (and tiny holes or hanging caps in closing layers) that
    # cannot be supported by its narrow walls.  Retain only cavity components
    # that survive erosion by the wall thickness; keep everything else solid
    # inside the unchanged outer section.
    printable = [part for part in polygons(cavity)
                 if not part.buffer(-wall_thickness*.5, join_style='mitre').is_empty]
    if not printable:
        return outer
    cavity = unary_union(printable)
    return outer.difference(cavity)


def brace_hollow_shells(outer_sections, shell_sections, *, reach, epsilon=1e-9):
    """Add support columns below isolated solid components of hollow shells.

    A hollow shell can expose an interior solid component above an empty
    cavity (for example the wall around a blind hole or a terrace).  Such a
    component has no earlier material beneath it, so advancing raster rows
    cannot start from a supported rim.  Extend its footprint downward through
    earlier layers until the column rests on existing shell material or the
    build plate.  Added material is intersected with each original outer
    section, so exterior holes and overhangs never change.
    """
    from .geometry import polygons

    if len(outer_sections) != len(shell_sections):
        raise ValueError("outer and shell layer counts must match")
    effective = list(shell_sections)
    added = []
    for index in range(len(effective)):
        geom = effective[index]
        if geom.is_empty:
            continue
        previous = effective[index - 1] if index else None
        supported = (previous.buffer(reach)
                     if previous is not None and not previous.is_empty else None)
        islands = [component for component in polygons(geom)
                   if component.area > epsilon
                   and not (supported is not None and component.intersects(supported))]
        for island in islands:
            footprint = island
            layer = index - 1
            layers = []
            while layer >= 0 and not footprint.is_empty:
                outer = outer_sections[layer]
                if outer.is_empty:
                    break
                piece = footprint.intersection(outer)
                if piece.is_empty or piece.area <= epsilon:
                    break
                current = effective[layer]
                effective[layer] = piece if current.is_empty else current.union(piece)
                layers.append(layer)
                if layer == 0:
                    break
                below = effective[layer - 1]
                below_support = (below.buffer(reach) if not below.is_empty
                                 else GeometryCollection())
                footprint = piece.difference(below_support)
                layer -= 1
            if layers:
                added.append({"source_layer": index, "layers": layers,
                              "area_mm2": float(island.area)})
    return effective, added


def sampled_shell_is_solid(mesh, settings, audit):
    """Check both normal reference layer grids on the complete unsplit solid."""
    from .geometry import section

    low, high = mesh.bounds[:, 2]
    height = settings.layer_height

    @lru_cache(maxsize=16)
    def section_at(z):
        return section(mesh, z)

    for layer in range(max(1, ceil((high-low)/height))):
        bottom = low+layer*height
        thickness = min(height, high-bottom)
        for z in (bottom+thickness/2, min(low+(layer+1)*height, high-1e-6)):
            audit.checkpoint()
            outer = section_at(float(z))
            shell = hollow_section(outer, sample_z=z, bounds=(low, high), section_at=section_at,
                                   wall_thickness=settings.hollow_wall_thickness,
                                   cap_thickness=settings.hollow_cap_thickness)
            if not shell.equals(outer):
                return False
    return True
