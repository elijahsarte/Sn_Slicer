"""Volume-preserving chart partitions rooted in the same actual parent."""

from itertools import combinations

import numpy as np
import trimesh
from manifold3d import Error, Manifold, Mesh64

from .audit import PlanningError
from .chunks import Chunk, _certified_exact_partition
from .geometry import polygons, section
from .math3d import frame, transform_points
from .proximity import closed_membership, indexed_parent, surface_contacts


def _attachment_faces(mesh, parent, tolerance, audit):
    parent = indexed_parent(parent)
    touches = surface_contacts(parent, mesh.vertices, tolerance, audit.checkpoint, inclusive=True)
    candidates = np.flatnonzero(touches[mesh.faces].all(axis=1) & (mesh.area_faces > 0.))
    selected = []
    for begin in range(0, len(candidates), 16):
        audit.checkpoint()
        ids = candidates[begin:begin+16]
        _, distance, nearest = trimesh.proximity.closest_point(parent, mesh.triangles_center[ids])
        opposite = np.einsum("ij,ij->i", mesh.face_normals[ids], parent.face_normals[nearest])
        selected.extend(ids[(distance <= tolerance) & (opposite < -.99999)])
    return np.asarray(selected, dtype=int)


def _attachment_centers(mesh, faces, audit):
    """Cluster connected shared faces by their inward normal directions."""
    adjacency = {face: [] for face in faces}
    for a, b in mesh.face_adjacency:
        if a in adjacency and b in adjacency:
            adjacency[a].append(b)
            adjacency[b].append(a)
    seen = set()
    centers = []
    minimum_dot = np.cos(np.pi/4)
    for face in faces:
        if face in seen:
            continue
        audit.checkpoint()
        frontier = [face]
        seen.add(face)
        connected = []
        while frontier:
            current = frontier.pop()
            connected.append(current)
            for adjacent in adjacency[current]:
                if adjacent not in seen:
                    seen.add(adjacent)
                    frontier.append(adjacent)
        normals = -mesh.face_normals[connected]
        weights = mesh.area_faces[connected]
        modes = [int(np.argmax(weights))]
        while True:
            matches = normals @ normals[modes].T
            nearest = matches.max(axis=1)
            farthest = int(np.argmin(nearest))
            if nearest[farthest] >= minimum_dot:
                break
            modes.append(farthest)
            if len(centers)+len(modes) > 16:
                return []
        labels = np.argmax(matches, axis=1)
        for label in range(len(modes)):
            ids = np.asarray(connected)[labels == label]
            centers.append(np.average(mesh.triangles_center[ids], axis=0, weights=mesh.area_faces[ids]))
        if len(centers)>16:
            return []
    return centers


def _material_components(mesh, audit):
    """Keep closed inward surfaces with the smallest outer solid containing them."""
    surfaces = list(mesh.split(only_watertight=False, repair=False))
    if any(not surface.is_watertight or not surface.is_winding_consistent or surface.volume == 0.
           for surface in surfaces):
        return []
    outer = [surface for surface in surfaces if surface.volume > 0.]
    cavities = [[] for _ in outer]
    for void in (surface for surface in surfaces if surface.volume < 0.):
        audit.checkpoint()
        choices = []
        for i, surface in enumerate(outer):
            if not (np.all(void.bounds[0] > surface.bounds[0])
                    and np.all(void.bounds[1] < surface.bounds[1])):
                continue
            inside, resolved = closed_membership(surface, void.vertices[:1], audit)
            if resolved is not None and not resolved[0]:
                # An unresolved smaller shell could be the true owner.
                return []
            if inside[0]:
                choices.append(i)
        if not choices:
            return []
        # The native Boolean returned valid disjoint boundary surfaces. A
        # connected enclosed surface can't straddle its enclosing boundary.
        owner = min(choices, key=lambda i: outer[i].volume)
        cavities[owner].append(void)
    return [trimesh.util.concatenate([surface, *voids]) if voids else surface
            for surface, voids in zip(outer, cavities)]


def _cut_regions(solid, centers, audit, *, pair_fraction=.5):
    pieces = []
    for i, center in enumerate(centers):
        audit.checkpoint()
        region = solid
        for j, other in enumerate(centers):
            if i == j:
                continue
            direction = other-center
            length = np.linalg.norm(direction)
            if length < 1e-8:
                return []
            # Keep the side whose centers are at least as close to this seed.
            if len(centers) == 2 and pair_fraction != .5:
                from .field_layouts import complementary_pair_plane
                _, offset = complementary_pair_plane(centers[0], centers[1], pair_fraction)
                if i == 1:
                    offset = -offset
            else:
                offset = float((other@other-center@center)*.5/length)
            region = region.split_by_plane(tuple(direction/length), offset)[1]
            if region.status() != Error.NoError:
                return []
        if region.is_empty():
            continue
        raw = region.to_mesh64()
        body = trimesh.Trimesh(np.array(raw.vert_properties)[:, :3], np.array(raw.tri_verts), process=False)
        components = _material_components(body, audit)
        if not components:
            return []
        pieces.extend(components)
        if len(pieces)>16:
            return []
    return pieces


def _rooted_chart(chunk, piece, parent, number, tolerance, audit):
    shared = _attachment_faces(piece, parent, tolerance, audit)
    if not len(shared):
        return None
    weights = piece.area_faces[shared]
    origin = np.average(piece.triangles_center[shared], axis=0, weights=weights)
    direction = -np.average(piece.face_normals[shared], axis=0, weights=weights)
    if np.linalg.norm(direction) < 1e-8:
        return None
    to_chunk = frame(origin, direction)
    inverse = np.linalg.inv(to_chunk)
    local, substrate = piece.copy(), parent.copy()
    local.apply_transform(inverse)
    substrate.apply_transform(inverse)
    points = piece.vertices[np.unique(piece.faces[shared])]
    chart = Chunk(f"{chunk.id}-chart-{number+1:02d}", local, chunk.to_part@to_chunk,
                  parent=chunk.parent, support_points=transform_points(inverse, points),
                  depth=chunk.depth+1, substrate=substrate)
    return chart, to_chunk


def _fit_partition(chunk, pieces, tolerance, audit):
    mesh, parent = chunk.mesh, chunk.substrate
    volume_error = abs(sum(piece.volume for piece in pieces)-mesh.volume)
    if len(pieces)<2 or any(not piece.is_volume for piece in pieces) or volume_error > max(1e-6, abs(mesh.volume)*1e-9):
        return []

    charts = []
    for number, piece in enumerate(pieces):
        chart = _rooted_chart(chunk, piece, parent, number, tolerance, audit)
        if chart is None:
            return []
        charts.append(chart)
    audit.emit("field_partition", "Prepared a volume-preserving partition of the source attachment",
               data={"chunk": chunk.id, "pieces":len(charts), "volume_error_mm3": volume_error,
                     "phase":"geometry_preparation"})
    return charts


def rejoining_attachment_layout(chunk, settings, tolerance, audit, solid=None, *, refine_height=False):
    """Keep distinct parent-rooted branches intact up to a shared upper domain."""
    if len(chunk.support_points) < 3:
        return []
    layer = settings.layer_height
    first = float(np.max(np.asarray(chunk.support_points)[:, 2]))+2*layer
    last = float(chunk.mesh.bounds[1, 2])-2*layer
    if last-first < 4*layer:
        return []
    if solid is None:
        from .solid_boolean import manifold_solid
        solid = manifold_solid(chunk.mesh)
        if solid.status() != Error.NoError:
            return []

    def material(solid_piece):
        if solid_piece.is_empty() or solid_piece.status() != Error.NoError:
            return None, []
        raw = solid_piece.to_mesh64()
        body = trimesh.Trimesh(np.asarray(raw.vert_properties)[:, :3], np.asarray(raw.tri_verts), process=False)
        return body, sorted(_material_components(body, audit), key=lambda part: tuple(part.centroid))

    def at_height(height, minimum_roots):
        audit.checkpoint()
        upper, lower = solid.split_by_plane((0., 0., 1.), float(height))
        lower_body, roots = material(lower)
        upper_body, continuations = material(upper)
        pieces = roots+continuations
        if not 0 < len(continuations) < len(roots) or len(roots) < minimum_roots or len(pieces) > 16:
            return [], 0
        error = abs(sum(piece.volume for piece in pieces)-chunk.mesh.volume)
        if (error > max(1e-6, abs(chunk.mesh.volume)*1e-9)
                or any(not piece.is_volume or piece.volume < settings.minimum_chunk_volume for piece in pieces)):
            return [], 0
        charts = [_rooted_chart(chunk, piece, chunk.substrate if index < len(roots) else lower_body,
                                index, tolerance, audit) for index, piece in enumerate(pieces)]
        if any(chart is None for chart in charts):
            return [], 0
        # A rejoin can only be a dependency if the cut really contains
        # positive-area interfaces. Every root must support an upper piece.
        if not all(len(_attachment_faces(upper_body, root, tolerance, audit)) for root in roots):
            return [], 0
        prerequisites = tuple(chart.id for chart, _ in charts[:len(roots)])
        for chart, _ in charts[len(roots):]:
            chart.after = prerequisites
        return charts, len(roots)

    for fraction in (.5, .36, .64):
        height = first+(last-first)*fraction
        charts, roots = at_height(height, 2)
        if not charts:
            continue
        baseline = height
        if refine_height:
            ceiling = last
            # Search above the first certified cut. Local changes in topology
            # can be nonmonotone, so only a fully checked midpoint replaces a
            # known layout. Declined midpoints steer this bounded proposal.
            while ceiling-height > layer:
                trial = (height+ceiling)/2
                alternative, count = at_height(trial, roots)
                if alternative:
                    charts, roots, height = alternative, count, trial
                else:
                    ceiling = trial
            if height == baseline:
                return []
        audit.emit('field_rejoining_partition', 'Separated parent-rooted branches below their shared continuation',
                   data={'chunk': chunk.id, 'height_mm': height, 'initial_height_mm': baseline,
                         'roots': roots, 'continuations': len(charts)-roots,
                         'volume_error_mm3': abs(sum(piece.mesh.volume for piece, _ in charts)-chunk.mesh.volume),
                         'continuation_waits_for_all_roots': True})
        return charts
    return []


def _charts_on_attached_core(chunk, core, remainder, settings, tolerance, audit):
    from .solid_boolean import manifold_solid

    if not surface_contacts(core, chunk.support_points, tolerance, audit.checkpoint, inclusive=True).all():
        return []
    rooted = _rooted_chart(chunk, core, chunk.substrate, 0, tolerance, audit)
    if rooted is None:
        return []
    minimum = max(1e-10, abs(chunk.mesh.volume)*1e-12)
    pieces = []
    for branch in _material_components(remainder, audit):
        if branch.volume < minimum:
            continue
        faces = _attachment_faces(branch, core, tolerance, audit)
        centers = _attachment_centers(branch, faces, audit)
        parts = _cut_regions(manifold_solid(branch), centers, audit) if len(centers) > 1 else [branch]
        if not parts:
            return []
        pieces.extend(parts)
    error = abs(core.volume+sum(piece.volume for piece in pieces)-chunk.mesh.volume)
    if (not 1 <= len(pieces) < 16 or error > max(1e-6, abs(chunk.mesh.volume)*1e-9)
            or any(not piece.is_volume or piece.volume < settings.minimum_chunk_volume for piece in pieces)):
        return []
    charts = [_rooted_chart(chunk, piece, core, i, tolerance, audit) for i, piece in enumerate(pieces, start=1)]
    if not all(charts):
        return []
    for chart, _ in charts:
        chart.after = (rooted[0].id,)
    return [rooted, *charts]


def attached_core_layout(chunk, settings, audit):
    """Keep a connected core when a separated section grows above a shared join."""
    if chunk.substrate is None or len(chunk.support_points) < 3:
        return []
    low, high = chunk.mesh.bounds[:, 2]
    layer = settings.layer_height
    slope = np.tan(np.deg2rad(settings.max_overhang))
    tolerance = min(1e-6, settings.chord_tolerance*1e-3)
    above_attachment = float(np.max(np.asarray(chunk.support_points)[:, 2]))
    previous, previous_z = [], None
    for offset in range(1, int(np.ceil((high-low)/layer))):
        z = float(low+offset*layer)
        if z <= above_attachment:
            continue
        audit.checkpoint()
        try:
            current = polygons(section(chunk.mesh, z))
        except PlanningError as exc:
            if exc.code != 'OPEN_CONTOUR':
                raise
            previous, previous_z = [], None
            continue
        if len(previous) == 1 and len(current) > 1:
            permitted = previous[0].buffer((z-previous_z)*slope+1e-5)
            separate = [polygon for polygon in current
                        if polygon.area > settings.line_width**2 and polygon.disjoint(permitted)]
            if separate:
                pair = _certified_exact_partition(chunk.mesh, previous[0], previous_z,
                                                  chunk.support_points, settings, audit)
                if pair is not None:
                    charts = _charts_on_attached_core(chunk, *pair, settings, tolerance, audit)
                    if charts:
                        error = abs(sum(piece.mesh.volume for piece, _ in charts)-chunk.mesh.volume)
                        audit.emit('field_attached_core_partition', 'Separated a connected core from later protrusions',
                                   data={'chunk': chunk.id, 'height_mm': previous_z, 'pieces': len(charts),
                                         'separate_section_area_mm2': sum(polygon.area for polygon in separate),
                                         'volume_error_mm3': error})
                        return charts
        previous, previous_z = current, z
    return []


def attachment_layouts(chunk, settings, audit, *, include_rejoining=True):
    """Generate complementary, parent-rooted source partitions in trial order."""
    parent, mesh = chunk.substrate, chunk.mesh
    tolerance = min(1e-6, settings.chord_tolerance*1e-3)
    faces = _attachment_faces(mesh, parent, tolerance, audit)
    centers = _attachment_centers(mesh, faces, audit)
    if len(centers)<2:
        return
    solid = Manifold(Mesh64(np.array(mesh.vertices), np.array(mesh.faces, dtype=np.uint64)))
    if solid.status() != Error.NoError:
        return
    if include_rejoining:
        staged = rejoining_attachment_layout(chunk, settings, tolerance, audit, solid)
        if staged:
            yield staged
    charts = _fit_partition(chunk, _cut_regions(solid, centers, audit), tolerance, audit)
    yielded = int(bool(charts))
    if charts:
        yield charts
    # Coarser complementary cells can avoid carving a disconnected strip
    # away from its real attachment. Repartition the entire original solid.
    pairs = sorted(combinations(centers, 2), key=lambda pair: -np.linalg.norm(pair[0]-pair[1]))
    consumed = 0
    if len(centers) > 2:
        for pair in pairs[:8]:
            if yielded >= 2:
                break
            consumed += 1
            audit.checkpoint()
            charts = _fit_partition(chunk, _cut_regions(solid, pair, audit), tolerance, audit)
            if charts:
                yielded += 1
                yield charts
    # A midpoint cut can leave both pieces with poor build-coordinate
    # ordering even though each retains a real attachment. Shift a shared
    # plane along the root-to-root interval, always cutting complementary
    # halves of the entire source, and rerun all volume/contact gates.
    for pair in pairs[:2]:
        for fraction in (.35, .65, .2, .8):
            audit.checkpoint()
            charts = _fit_partition(chunk, _cut_regions(solid, pair, audit, pair_fraction=fraction), tolerance, audit)
            if charts:
                yield charts
    if len(centers) > 2:
        for pair in pairs[consumed:8]:
            audit.checkpoint()
            charts = _fit_partition(chunk, _cut_regions(solid, pair, audit), tolerance, audit)
            if charts:
                yield charts


def attachment_charts(chunk, settings, audit):
    """Return the first checked layout and its chart-to-whole transforms."""
    return next(attachment_layouts(chunk, settings, audit), [])
