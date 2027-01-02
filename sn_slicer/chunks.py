from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from shapely.ops import unary_union

from .audit import PlanningError
from .geometry import HorizontalSections, mesh_from_polygon, polygons
from .math3d import frame, transform_points, unit
from .notebook_math import plane_fit
from .solid_boolean import boolean, exact_boolean
from .proximity import surface_contacts
from .performance import timed


@dataclass
class Chunk:
    id: str
    mesh: trimesh.Trimesh
    to_part: np.ndarray
    parent: str | None = None
    support_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    depth: int = 0
    part_mesh: trimesh.Trimesh | None = None
    homogeneity: list = field(default_factory=list)
    classification: dict | None = None
    substrate: trimesh.Trimesh | None = None
    after: tuple[str, ...] = ()
    source_id: str | None = None
    internal_bottom: bool = False
    internal_top: bool = False
    layer_offset: int = 0
    skin_context: trimesh.Trimesh | None = None


@timed('geometry.support_transition')
def _support_transition(mesh, settings, initial_bed=False, extra_support=None, diagnostics=None,
                        printed_footprint=False):
    lo, hi = mesh.bounds[:, 2]
    # Use the same planes as actual deposition. Coarse 80-plane scans missed
    # narrow transitions, then labelled an unsupported core as its own base.
    from .homogeneity import layer_planes
    count,cap = layer_planes(lo,hi,settings.layer_height,1e-5)
    first = lo+min(1e-5,(hi-lo)*.25)
    heights = np.r_[first, np.minimum(lo+np.arange(1, count+1)*settings.layer_height, cap)]
    if initial_bed:
        # The physical bed supports the entire first deposition layer. The
        # object's infinitesimal z=0 section is not the bed's footprint.
        heights = heights[1:]
    sections = HorizontalSections(mesh)
    previous = sections(heights[0])
    previous_printable = None
    if printed_footprint:
        # A section component contributes to actual material support only when
        # the deposition pipeline can place a bead in it. Very narrow slivers
        # and sub-threshold gap-fill patches are absent from the printed layer,
        # so a later growing island cannot claim them as support. Attached
        # charts enable this check; bed-rooted chart acceptance keeps its
        # recorded behaviour.
        ratio = settings.gap_min_width_ratio if settings.adaptive_gap_fill else 1.0
        minimum_width = max(1e-9, settings.line_width*min(1.0, max(0.0, ratio)))
        radius = minimum_width*.5
        core_area = minimum_width*max(settings.chord_tolerance, 1e-9)
        tiny_area = max(1e-12, (settings.chord_tolerance*.01)**2)
        def printable_parts(geometry):
            parts = []
            for poly in polygons(geometry):
                if poly.is_empty or poly.area <= 0.:
                    continue
                eroded = poly.buffer(-radius)
                if not eroded.is_empty and eroded.area > core_area:
                    parts.append(poly)
            return parts
        previous_printable = unary_union(printable_parts(previous))
    for layer, (z0, z) in enumerate(zip(heights[:-1], heights[1:]), start=int(initial_bed)):
        current = sections(z)
        thickness = min(settings.layer_height, hi-(lo+layer*settings.layer_height))
        if layer == 0 and not initial_bed and extra_support is not None:
            # A non-bed-rooted chunk has no earlier section of its own before
            # the first physical layer. The growth comparison below starts
            # from the near-bottom section and therefore cannot detect a
            # prismatic first layer whose footprint extends beyond its real
            # parent support. Query the unchanged parent witness for the
            # complete first-layer section at the same plane and thickness
            # used by conventional_paths. A rejected first layer returns the
            # same (previous_z, previous_section) transition tuple.
            if not extra_support(float(z), float(thickness), current):
                if diagnostics is not None:
                    diagnostics.update(previous_section_z_mm=float(z0), section_z_mm=float(z),
                                       section_area_mm2=float(current.area), excess_area_mm2=float(current.area),
                                       allowed_growth_mm=0.0, parent_contact_tested=True,
                                       first_layer_parent_check=True)
                return float(z0), previous
            if printed_footprint:
                previous = current
                previous_printable = unary_union(printable_parts(current))
                continue
        # MaterialSupport tests bead undersides against earlier material. An
        # extra half-line-width here hid steep attachment transitions and
        # selected an identity field for paths that could not pass that test.
        allowed_growth = (z-z0)*np.tan(np.deg2rad(settings.max_overhang))+1e-5
        if printed_footprint:
            current_parts = printable_parts(current)
            current_printable = unary_union(current_parts)
            if current_printable.is_empty:
                previous = current
                previous_printable = current_printable
                continue
            permitted = previous_printable.buffer(allowed_growth)
            excess = current_printable.difference(permitted)
            accepted_new = None
            new_outside = []
            for poly in current_parts:
                overlaps = (not previous_printable.is_empty
                            and poly.intersection(previous_printable).area > tiny_area)
                if overlaps:
                    continue
                outside = poly.difference(permitted)
                if outside.area > tiny_area:
                    new_outside.append(outside)
            if new_outside:
                accepted_new = unary_union(new_outside)
                if extra_support is None or not extra_support(float(z), float(thickness), accepted_new):
                    if diagnostics is not None:
                        diagnostics.update(previous_section_z_mm=float(z0), section_z_mm=float(z),
                                           section_area_mm2=float(current.area),
                                           excess_area_mm2=float(excess.area),
                                           allowed_growth_mm=float(allowed_growth),
                                           parent_contact_tested=extra_support is not None,
                                           new_disconnected_component=True,
                                           new_component_area_mm2=float(accepted_new.area))
                    return float(z0), previous
            remaining = excess if accepted_new is None else excess.difference(accepted_new)
            if remaining.area > settings.line_width**2:
                if extra_support is None or not extra_support(float(z), float(thickness), remaining):
                    if diagnostics is not None:
                        diagnostics.update(previous_section_z_mm=float(z0), section_z_mm=float(z),
                                           section_area_mm2=float(current.area),
                                           excess_area_mm2=float(remaining.area),
                                           allowed_growth_mm=float(allowed_growth),
                                           parent_contact_tested=extra_support is not None)
                    return float(z0), previous
            previous = current
            previous_printable = current_printable
            continue
        permitted = previous.buffer(allowed_growth)
        excess = current.difference(permitted)
        if excess.area > settings.line_width**2:
            if extra_support is not None and extra_support(float(z), float(thickness), excess):
                previous = current
                continue
            if diagnostics is not None:
                diagnostics.update(previous_section_z_mm=float(z0), section_z_mm=float(z),
                                   section_area_mm2=float(current.area), excess_area_mm2=float(excess.area),
                                   allowed_growth_mm=float(allowed_growth),
                                   parent_contact_tested=extra_support is not None)
            return float(z0), previous
        previous = current
    return None


def _unsupported(mesh, settings, initial_bed=False):
    return _support_transition(mesh, settings, initial_bed) is not None


def _partition_cut(local, footprint, split_height, cut_tolerance):
    low, high = local.bounds[:, 2]
    prisms = [mesh_from_polygon(p.buffer(cut_tolerance, join_style='mitre') if cut_tolerance else p,
                                split_height-0.01, high+0.01) for p in polygons(footprint)]
    lower_extent = np.r_[local.extents[:2]+2, split_height-low+0.02]
    lower_slab = trimesh.creation.box(lower_extent)
    lower_slab.apply_translation([*local.bounds.mean(axis=0)[:2], (low+split_height)/2])
    prisms.append(lower_slab)
    prism = boolean(prisms, "union") if len(prisms) > 1 else prisms[0]
    core = boolean([local, prism], "intersection")
    remainder = boolean([local, prism], "difference")
    return core, remainder


def _attachment_mask(core, branch, settings, audit):
    tolerance = (min(1e-6, settings.chord_tolerance*1e-3)
                 if settings.instruction_shortcut_version >= 5 else
                 max(1e-4, settings.chord_tolerance*.1))
    vertex_hits = surface_contacts(core, branch.vertices, tolerance, audit.checkpoint)
    mask = np.all(vertex_hits[branch.faces], axis=1)
    mask &= np.isfinite(branch.area_faces) & (branch.area_faces > 0)
    ids = np.flatnonzero(mask)
    if not len(ids):
        return mask
    centers = branch.triangles_center[ids]
    center_hits = surface_contacts(core, centers, tolerance, audit.checkpoint)
    mask[ids] &= center_hits
    if settings.instruction_shortcut_version >= 5:
        ids = np.flatnonzero(mask)
        matched_centers = branch.triangles_center[ids]
        for start in range(0, len(ids), 16):
            audit.checkpoint()
            faces = ids[start:start+16]
            _, _, nearest = trimesh.proximity.closest_point(core, matched_centers[start:start+16])
            mask[faces] &= np.einsum('ij,ij->i', branch.face_normals[faces],
                                     core.face_normals[nearest]) < -.99999
    return mask


def _boundary_clean(mesh):
    """Check for coincident vertices, non-manifold edges or folded faces.

    A watertight indexed mesh can still contain duplicate coordinates from a
    point-touching Boolean, an edge shared by more than two geometric faces,
    or two adjacent coplanar faces with opposite normals. Such a boundary is
    rejected before it reaches the tetrahedral mesher.
    """
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if len(faces) == 0 or len(np.unique(vertices, axis=0)) != len(vertices):
        return False
    edges = np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1)
                    .reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts != 2):
        return False
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    if not np.all(np.isfinite(cross)) or np.any(area2 <= 0):
        return False
    normals = cross / area2[:, None]
    edge_faces = {}
    for index, face in enumerate(faces):
        for start in range(3):
            first, second = int(face[start]), int(face[(start + 1) % 3])
            key = (min(first, second), max(first, second))
            edge_faces.setdefault(key, []).append(index)
    for adjacent in edge_faces.values():
        if len(adjacent) == 2 and float(np.dot(normals[adjacent[0]], normals[adjacent[1]])) <= -1.0 + 1e-9:
            return False
    return True


def _merge_detached_solids(remainder, islands, settings, audit, tolerance):
    """Merge each detached island with every remainder body it touches.

    An island can bridge two remainder bodies across the cut surface. Attach
    it to all touching bodies so the connected branch stays one closed solid.
    Filter zero-volume Boolean shell artifacts before checking the merged body;
    every positive-volume component and the total partition volume must stay
    unchanged.
    """
    volume_floor = max(1e-10, 1e-12 * (abs(remainder.volume) +
                                        sum(abs(b.volume) for b in islands)))
    pieces = [b for b in remainder.split() if abs(b.volume) > volume_floor]
    if not pieces:
        return None
    original = sum(b.volume for b in pieces) + sum(abs(b.volume) for b in islands)
    for island in islands:
        touching = [index for index, piece in enumerate(pieces)
                    if _attachment_mask(piece, island, settings, audit).any()]
        if not touching:
            return None
        expected = island.volume + sum(pieces[index].volume for index in touching)
        merged = island
        for index in touching:
            previous = merged.volume
            try:
                union = boolean([pieces[index], merged], 'union')
            except (ValueError, RuntimeError):
                return None
            components = [body for body in union.split()
                          if body.is_volume and abs(body.volume) > volume_floor]
            if len(components) != 1:
                return None
            merged = components[0]
            if abs(merged.volume - previous - pieces[index].volume) > tolerance:
                return None
        if abs(merged.volume - expected) > tolerance:
            return None
        touched = set(touching)
        pieces = [body for index, body in enumerate(pieces) if index not in touched]
        pieces.append(merged)
    if len(pieces) == 1:
        combined = pieces[0]
    else:
        vertices, faces, offset = [], [], 0
        for piece in pieces:
            vertices.append(piece.vertices)
            faces.append(piece.faces + offset)
            offset += len(piece.vertices)
        combined = trimesh.Trimesh(np.vstack(vertices), np.vstack(faces), process=False)
    if (not combined.is_volume or abs(combined.volume-original) > tolerance
            or not _boundary_clean(combined)):
        return None
    return combined


def _reconcile_detached_remainder(container, core, remainder, islands,
                                   settings, audit, tolerance):
    """Keep a clean legacy exact complement before trying the clean merge."""
    rounded = exact_boolean([container, core], "difference")
    rounded_valid = (rounded.is_volume
                     and abs(rounded.volume + core.volume - container.volume) <= tolerance)
    if rounded_valid and _boundary_clean(rounded):
        return rounded
    merged = _merge_detached_solids(remainder, islands, settings, audit, tolerance)
    if merged is not None:
        return merged
    if rounded_valid:
        return rounded
    return boolean([remainder, *islands], "union")


def _certified_exact_partition(local, footprint, height, support, settings, audit):
    return _certified_partition(local, footprint, height, support, settings, audit, 0.)


def _certified_partition(local, footprint, height, support, settings, audit, skin):
    """Apply the same volume, root and attachment gates to each internal cut."""
    try:
        core, remainder = _partition_cut(local, footprint, height, skin)
        if not core.is_volume or not remainder.is_volume:
            return None
        bodies = list(core.split())
        if len(bodies) != 1:
            rooted = [b for b in bodies if b.bounds[0,2] <= local.bounds[0,2]+1e-4]
            if len(rooted) != 1:
                return None
            core = rooted[0]
            tolerance = max(1e-4, local.volume*1e-6)
            islands = [b for b in bodies if b is not core]
            remainder = _reconcile_detached_remainder(
                local, core, remainder, islands, settings, audit, tolerance)
        if (not core.is_volume or not remainder.is_volume
                or core.volume < settings.minimum_chunk_volume
                or abs(core.volume+remainder.volume-local.volume) > max(1e-4, local.volume*1e-6)):
            return None
        if support is not None and len(support) and not surface_contacts(
                core, support, max(1e-4, settings.chord_tolerance*.1),
                audit.checkpoint, inclusive=True).all():
            return None
        branches = [b for b in remainder.split() if abs(b.volume) >= max(1e-10, local.volume*1e-12)]
        if not branches or any(not b.is_volume or b.volume < settings.minimum_chunk_volume
                               or not _attachment_mask(core,b,settings,audit).any() for b in branches):
            return None
        return core, remainder
    except PlanningError:
        raise
    except (ValueError, RuntimeError):
        # Numerical Boolean failure is a reason to try the existing skin cut.
        return None


def _refine_core(core, transition, support, settings, audit, name):
    """Trim a second support transition out of an already extracted core.

    A footprint prism can retain material that is attached elsewhere but still
    starts above an air gap. The transition gate found that start; split it
    again with the same certified Boolean, attachment and volume checks.
    The caller recomputes all protrusions from the original body relative to
    the final supported core, so no branch is attached to a discarded face.
    """
    low, high = core.bounds[:, 2]
    split_height, footprint = transition
    if footprint.is_empty:
        audit.emit("chunk", "No horizontal split substrate in this attachment frame; retain branch for field mapping", data={"chunk": name})
        return None
    cut_tolerance = min(1e-5, settings.chord_tolerance*1e-3) if settings.instruction_shortcut_version >= 5 else 0.
    exact = (_certified_exact_partition(core, footprint, split_height, support, settings, audit)
             if cut_tolerance else None)
    if exact is not None:
        new_core, remainder = exact
        audit.emit('chunk', 'Certified zero-skin partition preserves the supporting section',
                   data={'chunk': name, 'partition_skin_mm': 0.0})
    else:
        new_core, remainder = _partition_cut(core, footprint, split_height, cut_tolerance)
    if len(remainder.faces) == 0 or remainder.volume < settings.minimum_chunk_volume:
        return None
    if abs(new_core.volume+remainder.volume-core.volume) > max(0.005*core.volume, 1e-4):
        if exact is not None:
            raise PlanningError("CHUNK_VOLUME_LOSS", "Chunk decomposition did not conserve volume", before=core.volume, core=new_core.volume, remainder=remainder.volume)
        audit.emit("chunk", "Fallback core refinement did not conserve volume; keeping previous supported core", level="WARNING", data={"chunk": name, "before": core.volume, "core": new_core.volume, "remainder": remainder.volume})
        return None
    core_bodies = list(new_core.split())
    if len(core_bodies) != 1:
        rooted = [body for body in core_bodies if body.bounds[0, 2] <= low+1e-4]
        if len(rooted) != 1:
            audit.emit("chunk", "Ambiguous multiple support roots; retaining connected field domain", level="WARNING", data={"chunk": name})
            return None
        new_core = rooted[0]
        tolerance = max(1e-4, core.volume*1e-6)
        islands = [body for body in core_bodies if body is not new_core]
        remainder = _reconcile_detached_remainder(
            core, new_core, remainder, islands, settings, audit, tolerance)
        audit.emit("chunk", "Unsupported islands above a gap remain with the protruding branch", data={"chunk": name, "islands": len(core_bodies)-1})
    valid_core = new_core.volume >= settings.minimum_chunk_volume
    if valid_core and support is not None and len(support):
        valid_core = bool(surface_contacts(new_core, support, max(1e-4, settings.chord_tolerance*.1),
                                          audit.checkpoint, inclusive=True).all())
    if not valid_core or abs(new_core.volume+remainder.volume-core.volume) > max(1e-4, core.volume*1e-6):
        audit.emit("chunk", "Recursive split would lose its fixed attachment or partition accuracy; retain whole branch", data={"chunk": name, "core_volume": new_core.volume})
        return None
    branches = [b for b in remainder.split() if abs(b.volume) >= max(1e-10, core.volume*1e-12)]
    small_branches = [b for b in branches if abs(b.volume) < settings.minimum_chunk_volume]
    if small_branches:
        merged = boolean([new_core, *small_branches], "union")
        if len(merged.split()) != 1:
            return None
        small_ids = {id(b) for b in small_branches}
        branches = [b for b in branches if id(b) not in small_ids]
        new_core = merged
    if (not branches
            or any(not _attachment_mask(new_core, b, settings, audit).any() for b in branches)
            or abs(new_core.volume+remainder.volume-core.volume) > max(1e-4, core.volume*1e-6)):
        audit.emit("chunk", "Refined core does not keep every removed protrusion attached; retaining the larger core", data={"chunk": name, "core_volume": new_core.volume})
        return None
    audit.emit('chunk', f'{name}: unsupported overhang trimmed from supporting core',
               data={'volume': new_core.volume, 'removed_volume': remainder.volume,
                     'split_height': split_height, 'branches': len(branches)})
    return new_core, branches, split_height


def decompose(mesh, settings, audit):
    """Extract supported cores first, then attached outboard connected solids.

    Splits are exact mesh booleans, not voxel approximations. A finite recursive
    search is used; unresolved curved branches continue through the rotation
    field. Attachment and volume conservation are checked at every split.
    """
    output = []
    serial = 0

    def visit(local, to_part, parent=None, depth=0, support=None, part_domain=None, substrate=None, partition_skin=None, after=()):
        nonlocal serial
        audit.checkpoint()
        serial += 1
        name = f"chunk-{serial:03d}"
        chunk = Chunk(name, local, to_part, parent, np.empty((0, 3)) if support is None else support, depth)
        chunk.after = tuple(after)
        chunk.substrate = substrate
        chunk.part_mesh = part_domain if part_domain is not None else local.copy()
        if part_domain is None:
            chunk.part_mesh.apply_transform(to_part)
        transition = _support_transition(local, settings, initial_bed=parent is None) if settings.chunking and depth < settings.max_chunk_depth else None
        if transition is None:
            output.append(chunk)
            return
        low, high = local.bounds[:, 2]
        split_height, footprint = transition
        if footprint.is_empty:
            audit.emit("chunk", "No horizontal split substrate in this attachment frame; retain branch for field mapping", data={"chunk": name})
            output.append(chunk)
            return
        # Use the actual supporting section immediately before the overhang,
        # not the original footprint: a wide foot may narrow into a thin stem.
        # Already-supported material below that section stays in the core.
        # Assign numerical skins to the supported side of the internal cut.
        # This moves only the partition, never the source object's boundary;
        # both Boolean complements and conservation checks remain mandatory.
        cut_tolerance = min(1e-5, settings.chord_tolerance*1e-3) if settings.instruction_shortcut_version >= 5 else 0.
        if partition_skin is not None: cut_tolerance = partition_skin
        exact = (_certified_exact_partition(local, footprint, split_height, support, settings, audit)
                 if cut_tolerance else None)
        if exact is not None:
            from .meshing import boundary_edge_incidence

            core, remainder = exact
            skin = 0.
            # A watertight indexed mesh can still give the mesher four
            # faces on a single geometric edge. Try the existing internal
            # offset against the uncut source only for such boundaries.
            if any(boundary_edge_incidence(m)[0] for m in exact):
                alternate = _certified_partition(local, footprint, split_height, support,
                                                  settings, audit, cut_tolerance)
                if alternate is not None and not any(boundary_edge_incidence(m)[0] for m in alternate):
                    core, remainder = alternate
                    skin = cut_tolerance
            cut_tolerance = skin
            audit.emit('chunk', 'Certified alternative internal partition separates coincident edges'
                       if skin else 'Certified zero-skin partition preserves the supporting section',
                       data={'chunk':name,'partition_skin_mm':skin})
        else:
            core, remainder = _partition_cut(local, footprint, split_height, cut_tolerance)
        if len(remainder.faces) == 0 or remainder.volume < settings.minimum_chunk_volume:
            output.append(chunk)
            return
        if abs(core.volume+remainder.volume-local.volume) > max(0.005*local.volume, 1e-4):
            if exact is not None:
                raise PlanningError("CHUNK_VOLUME_LOSS", "Chunk decomposition did not conserve volume", before=local.volume, core=core.volume, remainder=remainder.volume)
            audit.emit("chunk", "Fallback partition did not conserve volume; retaining connected branch for field mapping", level="WARNING", data={"chunk": name, "before": local.volume, "core": core.volume, "remainder": remainder.volume})
            output.append(chunk)
            return
        core_bodies = list(core.split())
        if len(core_bodies) != 1:
            # An overhanging branch may re-enter the footprint after crossing an air gap. Only
            # the body connected to the supporting base is actually supported;
            # put higher islands back into the unprinted remainder.
            rooted = [body for body in core_bodies if body.bounds[0, 2] <= low+1e-4]
            if len(rooted) != 1:
                audit.emit("chunk", "Ambiguous multiple support roots; retaining connected field domain", level="WARNING", data={"chunk": name})
                output.append(chunk)
                return
            core = rooted[0]
            # Recompute the complement from the rooted core so detached islands
            # and the outer remainder form clean closed branch solids instead
            # of a non-manifold union along shared edges.
            islands = [body for body in core_bodies if body is not core]
            tolerance = max(1e-4, local.volume*1e-6)
            remainder = _reconcile_detached_remainder(
                local, core, remainder, islands, settings, audit, tolerance)
            audit.emit("chunk", "Unsupported islands above a gap remain with the protruding branch", data={"chunk": name, "islands": len(core_bodies)-1})
        # A recursive cut must retain the *actual* previous attachment. A tiny
        # island at the minimum local Z is not a replacement for that substrate.
        valid_core = core.volume >= settings.minimum_chunk_volume
        if valid_core and support is not None and len(support):
            valid_core = bool(surface_contacts(core,support,max(1e-4,settings.chord_tolerance*.1),
                                               audit.checkpoint,inclusive=True).all())
        if not valid_core or abs(core.volume+remainder.volume-local.volume) > max(1e-4, local.volume*1e-6):
            audit.emit("chunk", "Recursive split would lose its fixed attachment or partition accuracy; retain whole branch", data={"chunk": name, "core_volume": core.volume})
            output.append(chunk)
            return
        chunk.mesh = core
        branches = list(remainder.split())
        small_branches = [b for b in branches if max(1e-10, local.volume*1e-12) <= abs(b.volume) < settings.minimum_chunk_volume]
        if small_branches:
            # Retain every sliver in the supporting solid. One tiny boolean
            # branch must not veto all independent, printable protrusions.
            merged = boolean([core, *small_branches], "union")
            if len(merged.split()) != 1:
                if cut_tolerance:
                    audit.emit('chunk','Expanded partition leaves disconnected small solids; retrying the original internal cut',
                               data={'chunk':name,'partition_skin_mm':cut_tolerance})
                    serial -= 1
                    visit(local,to_part,parent,depth,support,part_domain,substrate,partition_skin=0.)
                    return
                chunk.mesh = local
                audit.emit("chunk", "Small branch cannot be attached to core; retaining connected domain", level="WARNING", data={"chunk": name})
                output.append(chunk)
                return
            small_ids = {id(b) for b in small_branches}
            branches = [b for b in branches if id(b) not in small_ids]
            core = merged
            chunk.mesh = core
            audit.emit("chunk", "Sub-resolution branches retained in supporting core; larger branches remain separable", data={"chunk": name, "retained_volumes": [b.volume for b in small_branches]})
        base_core, base_remainder, base_branches = core, remainder, branches
        refinement_heights = []
        refined_branches = []
        for _ in range(32):
            if not (settings.chunking and depth < settings.max_chunk_depth):
                break
            next_transition = _support_transition(core, settings, initial_bed=parent is None)
            if next_transition is None:
                break
            refined = _refine_core(core, next_transition, support, settings, audit, name)
            if refined is None:
                break
            new_core, pieces, refined_height = refined
            if abs(new_core.volume + sum(p.volume for p in pieces) - core.volume) > max(1e-4, core.volume*1e-6):
                audit.emit("chunk", "Repeated core partition did not conserve volume; keeping the previous supported core", data={"chunk": name, "split_height": refined_height})
                break
            core = new_core
            refined_branches.extend(pieces)
            refinement_heights.append(refined_height)
        core_for_outer = base_core
        if refinement_heights:
            valid_refined = all(_attachment_mask(core, p, settings, audit).any() for p in refined_branches)
            if (valid_refined and abs(core.volume + sum(p.volume for p in refined_branches) - base_core.volume)
                    <= max(1e-4, base_core.volume*1e-6)):
                chunk.mesh = core
            else:
                remainder = exact_boolean([local, core], "difference")
                if (not remainder.is_volume
                        or abs(core.volume+remainder.volume-local.volume) > max(1e-4, local.volume*1e-6)):
                    raise PlanningError("CHUNK_VOLUME_LOSS", "Chunk decomposition did not conserve volume", before=local.volume, core=core.volume, remainder=remainder.volume)
                branches = [b for b in remainder.split() if abs(b.volume) >= max(1e-10, local.volume*1e-12)]
                small_branches = [b for b in branches if abs(b.volume) < settings.minimum_chunk_volume]
                if small_branches:
                    merged = boolean([core, *small_branches], "union")
                    if len(merged.split()) != 1:
                        audit.emit("chunk", "Refined core cannot retain a small branch; using the first supported core", data={"chunk": name})
                        core, remainder, branches = base_core, base_remainder, base_branches
                        refinement_heights = []
                        refined_branches = []
                        core_for_outer = base_core
                    else:
                        small_ids = {id(b) for b in small_branches}
                        branches = [b for b in branches if id(b) not in small_ids]
                        core = merged
                        audit.emit("chunk", "Sub-resolution branches retained in supporting core; larger branches remain separable", data={"chunk": name, "retained_volumes": [b.volume for b in small_branches]})
                refined_branches = []
                core_for_outer = core
                chunk.mesh = core
        chunk.mesh = core
        output.append(chunk)
        chunk.part_mesh = core.copy(); chunk.part_mesh.apply_transform(to_part)
        audit.emit("chunk", f"{name}: supported core extracted before protrusions", data={"volume": core.volume, "remainder_volume": local.volume-core.volume, "parent": parent, "split_height": split_height}, math={"core": "mesh ∩ (lower slab ∪ extrude(last supported section))", "remainder": "mesh \\ core", "to_part": to_part}, visual={"chunk": name, "mesh": {"vertices": transform_points(to_part, core.vertices), "faces": core.faces}})
        subtree_ids = {}

        def attach_branch(branch, frame_core, substrate_core, dependencies=()):
            # Do not discard small solids. Keep them as explicit chunks.
            if abs(branch.volume) < max(1e-10, local.volume*1e-12):
                audit.emit("chunk", "Discarded a zero-volume boolean artifact below numerical tolerance", level="WARNING", data={"volume": branch.volume, "parent": name})
                return []
            centers = branch.triangles_center
            mask = _attachment_mask(frame_core, branch, settings, audit)
            if not np.any(mask):
                raise PlanningError("DETACHED_CHUNK", "An extracted protrusion has no shared supporting face", chunk=name)
            weights = branch.area_faces[mask]
            origin = np.average(centers[mask], axis=0, weights=weights)
            # The branch's cut-face outward normals point back into its support.
            normal = -np.average(branch.face_normals[mask], axis=0, weights=weights)
            if np.linalg.norm(normal) < 1e-6:
                normal = branch.centroid-origin
            if np.linalg.norm(normal) < 1e-6:
                normal = -branch.face_normals[mask][int(np.argmax(weights))]
            normal = unit(normal)
            contact = branch.vertices[np.unique(branch.faces[mask])]
            # Uses plane_fit extracted from main.ipynb cell 3, lines 1-18.
            _, fitted = plane_fit(contact.T)
            planar_error = float(np.max(np.abs((contact-origin) @ fitted)))
            basis = frame(origin, normal)
            oriented = branch.copy()
            oriented.apply_transform(np.linalg.inv(basis))
            local_contact = transform_points(np.linalg.inv(basis), contact)
            audit.emit("attachment", "Shared face becomes the next chunk's local bed", data={"parent": name, "normal": normal, "contact_planarity_error": planar_error, "depth": depth+1}, math={"origin": origin, "frame": basis, "contact_points": contact}, visual={"support": transform_points(to_part, contact).tolist(), "normal_origin": transform_points(to_part, origin).tolist(), "normal": (to_part[:3, :3] @ normal).tolist()})
            # Keep the exact shared boundary in part coordinates. A round trip
            # through an attachment frame can perturb coplanar triangles at
            # machine epsilon and confuse subsequent Boolean predicates.
            part_branch = branch.copy(); part_branch.apply_transform(to_part)
            local_substrate = substrate_core.copy(); local_substrate.apply_transform(np.linalg.inv(basis))
            before = len(output)
            visit(oriented, to_part @ basis, name, depth+1, local_contact, part_branch, local_substrate, after=tuple(dependencies))
            return [c.id for c in output[before:]]

        for piece in sorted(refined_branches, key=lambda m: tuple(m.centroid)):
            subtree_ids[id(piece)] = attach_branch(piece, core, core)
        for branch in sorted(branches, key=lambda m: tuple(m.centroid)):
            dependencies = []
            for piece in refined_branches:
                if _attachment_mask(piece, branch, settings, audit).any():
                    dependencies.extend(subtree_ids.get(id(piece), []))
            attach_branch(branch, core_for_outer, core_for_outer, dependencies)

    bodies = list(mesh.split())
    # Preserve the source B-rep provenance only if this is the exact unchanged
    # connected input, not an arbitrary Boolean child or transformed mesh.
    # Without this, Trimesh.split() discards the exact section callback before
    # a single native STEP section can be used by the slicer.
    native = mesh.metadata.get('native_section')
    if (native is not None and len(bodies) == 1
            and len(bodies[0].faces) == len(mesh.faces)
            and np.allclose(bodies[0].bounds, mesh.bounds, rtol=0, atol=1e-9)):
        bodies[0].metadata['native_section'] = dict(native)
    for body in sorted(bodies, key=lambda m: float(m.bounds[0, 2])):
        if body.bounds[0, 2] > mesh.bounds[0, 2]+settings.layer_height:
            raise PlanningError("FLOATING_BODY", "A disconnected body floats above the bed; provide a connected support or reposition it")
        visit(body, np.eye(4))
    if settings.instruction_shortcut_version>=6:
        from .core_staging import stage_supported_cores
        output=stage_supported_cores(output,settings,audit)
    audit.emit("chunks", f"Prepared {len(output)} ordered chunk(s)", data={"chunks": [{"id": c.id, "parent": c.parent, "volume": c.mesh.volume, "to_part": c.to_part,'after':c.after,'source_chunk':c.source_id} for c in output]})
    return output


def plane_test_chunks(mesh, point, normal, settings, audit):
    """User-selected half-space test domain with a known planar substrate.

    Both halves come from one Manifold split operation. This is never installed
    as an automatic production decomposition; Planner marks the test as preview.
    """
    from manifold3d import Manifold, Mesh64, Error
    point, normal = np.asarray(point, dtype=float), np.asarray(normal, dtype=float)
    audit.set_state("custom_test_plane", {"point": point, "normal": normal})
    if point.shape != (3,) or normal.shape != (3,) or not np.isfinite([point, normal]).all() or not np.any(normal):
        raise PlanningError("TEST_PLANE", "Enter a finite plane point and a nonzero normal")
    normal = unit(normal)
    solid = Manifold(Mesh64(np.array(mesh.vertices, dtype=np.float64, copy=True), np.array(mesh.faces, dtype=np.uint64, copy=True)))
    positive, negative = solid.split_by_plane(tuple(normal), float(point @ normal))
    parts = []
    for half in (negative, positive):
        if half.status() != Error.NoError or half.is_empty():
            raise PlanningError("TEST_PLANE", "The plane must cut through the interior of the model", point=point, normal=normal)
        raw = half.to_mesh64()
        parts.append(trimesh.Trimesh(np.array(raw.vert_properties)[:, :3], np.array(raw.tri_verts), process=False))
    base, selected = parts
    mask = abs((selected.vertices-point) @ normal) < max(1e-6, settings.chord_tolerance*1e-4)
    contact = selected.vertices[mask]
    if len(contact) < 3:
        raise PlanningError("TEST_PLANE", "The selected region has no resolved planar attachment")
    basis = frame(point, normal)
    local = selected.copy(); local.apply_transform(np.linalg.inv(basis))
    chunks = [Chunk("test-base", base, np.eye(4), part_mesh=base),
              Chunk("test-region", local, basis, "test-base", transform_points(np.linalg.inv(basis), contact), 1, selected)]
    audit.emit("chunk_test_plane", "User-defined plane selects a testing-only region", data={"point": point, "normal": normal, "selected_volume": selected.volume, "assumed_base_volume": base.volume}, math={"partition": "positive = model intersect {n dot (x-p) >= 0}; base = model intersect {n dot (x-p) <= 0}", "to_part": basis}, visual={"mesh": {"vertices": selected.vertices, "faces": selected.faces}})
    return chunks
