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
    if cavity.is_empty:
        return outer
    return outer.difference(cavity)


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
