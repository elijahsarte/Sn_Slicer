from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .audit import PlanningError
from .config import Geometry

MODEL_FILTER = "3D objects (*.stl *.obj *.3mf *.amf *.ply *.off *.glb *.gltf *.step *.stp *.iges *.igs *.brep *.vtk *.vtu *.vtp);;All files (*)"


def allowed_path(path) -> Path:
    path = Path(path).expanduser().resolve()
    if any(part.casefold() == "old" for part in path.parts):
        raise ValueError("The Old directory is excluded from this application")
    return path


@dataclass
class Document:
    mesh: trimesh.Trimesh
    source: str
    digest: str
    translation: np.ndarray
    units: str = "mm"


def read_mesh(path) -> trimesh.Trimesh:
    path = allowed_path(path)
    suffix = path.suffix.lower()
    if suffix in (".step", ".stp", ".iges", ".igs", ".brep"):
        try:
            from .cad import read_cad
            mesh = read_cad(path)
        except ImportError as exc:
            raise PlanningError("CAD_DEPENDENCY", "STEP/IGES/BREP import requires the OpenCascade cad extra: pip install -e '.[cad]'") from exc
    elif suffix in (".vtk", ".vtu", ".vtp", ".vts", ".vtr"):
        import pyvista as pv
        data = pv.read(str(path)).extract_surface().triangulate()
        mesh = trimesh.Trimesh(data.points, data.faces.reshape(-1, 4)[:, 1:])
    else:
        loaded = trimesh.load_scene(str(path), process=True)
        mesh = loaded.to_mesh()
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise PlanningError("EMPTY_MODEL", "The file contains no triangle surface")
    return mesh


def load_document(path, scale=1.0, center=True, audit=None) -> Document:
    path = allowed_path(path)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Import scale must be finite and positive")
    mesh = read_mesh(path)
    mesh.apply_scale(scale)
    mesh.remove_unreferenced_vertices()
    if not np.isfinite(mesh.vertices).all():
        raise PlanningError("NONFINITE_MESH", "Model contains nonfinite vertices")
    if not mesh.is_watertight:
        raise PlanningError("OPEN_MESH", "Model is not watertight. Repair holes/nonmanifold edges before slicing; geometry was not silently filled.", vertices=len(mesh.vertices), faces=len(mesh.faces))
    if not mesh.is_winding_consistent:
        trimesh.repair.fix_normals(mesh, multibody=True)
    if mesh.volume < 0:
        mesh.invert()
    if mesh.volume <= 1e-9:
        raise PlanningError("ZERO_VOLUME", "Model has zero or invalid enclosed volume")
    shift = np.zeros(3)
    if center:
        shift = -np.array([*mesh.bounds.mean(axis=0)[:2], mesh.bounds[0, 2]])
        mesh.apply_translation(shift)
    with path.open("rb") as source_file:
        digest = hashlib.file_digest(source_file, "sha256").hexdigest()
    # Preserve original smooth surface/curve provenance *after* all global
    # centering/scaling transformations. Exact source sections are available
    # for unchanged root geometry; Boolean-derived chunks fall back to meshes.
    if path.suffix.lower() in ('.step','.stp','.iges','.igs','.brep'):
        mesh.metadata['native_section']={'path':str(path),'sha256':digest,
                                         'scale':float(scale),'translation':shift.tolist(),
                                         'bounds':np.asarray(mesh.bounds).tolist()}
    if audit:
        audit.emit("import", f"Loaded {path.name}: {len(mesh.faces):,} triangles", data={"path": str(path), "sha256": digest, "scale": scale, "translation": shift, "bounds": mesh.bounds, "volume": mesh.volume}, visual={"mesh": {"vertices": mesh.vertices, "faces": mesh.faces}})
    return Document(mesh, str(path), digest, shift)


def polygons(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [p for g in getattr(geometry, "geoms", []) for p in polygons(g)]


def _rings_from_cross_section(cs):
    """Convert a manifold3d.CrossSection (Clipper2) into valid Shapely polygons."""
    polys = cs.to_polygons()
    if not polys:
        return Polygon()
    result = Polygon()
    for ring in polys:
        if len(ring) < 3:
            continue
        p = Polygon(ring)
        if not p.is_valid:
            p = make_valid(p)
        for child in polygons(p):
            if child.area > 0:
                result = result.symmetric_difference(child)
    return result


def clipper_boolean(a, b, op="difference"):
    """Clipper2-backed (manifold3d.CrossSection) 2D boolean fallback for messy inputs."""
    import manifold3d as m3d

    def to_cs(geom):
        contours = []
        for p in polygons(geom):
            contours.append(np.asarray(p.exterior.coords, dtype=np.float64)[:-1])
            for interior in p.interiors:
                contours.append(np.asarray(interior.coords, dtype=np.float64)[:-1])
        return m3d.CrossSection(contours, m3d.FillRule.EvenOdd) if contours else m3d.CrossSection()

    cs_a, cs_b = to_cs(a), to_cs(b)
    if op == "union":
        out = cs_a + cs_b
    elif op == "intersection":
        out = cs_a ^ cs_b
    elif op == "difference":
        out = cs_a - cs_b
    elif op == "symmetric_difference":
        out = (cs_a - cs_b) + (cs_b - cs_a)
    else:
        raise ValueError(f"Unknown 2D boolean operation: {op}")
    return _rings_from_cross_section(out)


def area_region(geometry):
    """Regular closed 2-D material only: discard isolated zero-area linework.

    make_valid may return a mixed Polygon/LineString collection for a closed
    ring with a retraced edge. Such lines have no cross-sectional material;
    carrying them into an area overlay can crash GEOS (even against EMPTY).
    Falls back to Clipper2 (manifold3d.CrossSection) on GEOSException.
    Do not buffer or snap: preserve all positive-area polygons and holes.
    """
    from shapely.errors import GEOSException
    import manifold3d as m3d

    if geometry.is_empty:
        return Polygon()
    if geometry.geom_type in ('Polygon', 'MultiPolygon') and geometry.is_valid:
        return geometry
    try:
        parts = polygons(make_valid(geometry) if not geometry.is_valid else geometry)
        return unary_union(parts) if parts else Polygon()
    except GEOSException:
        contours = []
        for p in polygons(geometry):
            if len(p.exterior.coords) >= 4:
                contours.append(np.asarray(p.exterior.coords, dtype=np.float64)[:-1])
            for interior in p.interiors:
                if len(interior.coords) >= 4:
                    contours.append(np.asarray(interior.coords, dtype=np.float64)[:-1])
        if not contours:
            return Polygon()
        return _rings_from_cross_section(m3d.CrossSection(contours, m3d.FillRule.EvenOdd))


class HorizontalSections:
    """Sorted sweep-line interval index over triangle heights for one immutable mesh."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.depths = None
        if len(mesh.faces) >= 1024 and np.isfinite(mesh.vertices).all():
            z = np.asarray(mesh.vertices[:, 2])
            corners = z[mesh.faces]
            minimum = corners.min(axis=1)
            maximum = corners.max(axis=1)
            order = np.argsort(minimum, kind="mergesort")
            s_min = minimum[order]
            s_max = maximum[order]
            prefix_max = np.maximum.accumulate(s_max)
            self.depths = (z, order, s_min, s_max, prefix_max)

    def __call__(self, height):
        return section(self.mesh, height, _depths=self.depths)


def _section_from_edges(mesh, height, local_faces=None):
    """Recover closed cuts by shared source edge, without joining nearby tips.

    Use the same positive-side convention as mesh_plane. At a vertex on
    the plane, a triangle with two positive corners connects two crossings
    at one point. Retain this zero-length link until the cycles are known.
    """
    from trimesh.constants import tol

    if not isinstance(mesh, trimesh.Trimesh):
        return None
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if local_faces is not None:
        faces = faces[local_faces]
    offsets = vertices[:, 2] - height
    above = offsets[faces] > tol.merge
    active = above.any(axis=1) & ~above.all(axis=1)
    faces, above = faces[active], above[active]
    if not len(faces):
        return None

    # Each directed triangle crosses once in each direction. Index both
    # crossings by (low vertex, high vertex), irrespective of face order.
    i, j = np.nonzero(above & ~np.roll(above, -1, axis=1))
    low, high = faces[i, (j + 1) % 3], faces[i, j]
    starts = list(zip(low, high))
    i, j = np.nonzero(~above & np.roll(above, -1, axis=1))
    ends = list(zip(faces[i, j], faces[i, (j + 1) % 3]))
    following = dict(zip(starts, ends))
    if len(following) != len(faces) or following.keys() != set(ends):
        return None

    fraction = np.where(offsets[low] < -tol.merge, -offsets[low], 0.) / (
        offsets[high] - offsets[low])
    xy = vertices[low, :2] + fraction[:, None] * (vertices[high, :2] - vertices[low, :2])
    if not np.isfinite(xy).all():
        return None
    locations = dict(zip(starts, xy))
    result = Polygon()
    for first in starts:
        if first not in following:
            continue
        key = first
        ring = []
        while key in following:
            ring.append(locations[key])
            key = following.pop(key)
        if key != first or len(ring) < 3:
            return None
        polygon = area_region(make_valid(Polygon(ring)))
        result = area_region(result.symmetric_difference(polygon))
    return result


def section(mesh, height, *, _depths=None):
    native=mesh.metadata.get('native_section')
    if native:
        from .cad import native_section
        # Exact B-rep sampling is allowed only while the mesh still occupies
        # its imported global bounds. A transformed/cropped child must not
        # silently inherit sections from a different CAD coordinate frame.
        same_bounds=np.allclose(np.asarray(native['bounds']),mesh.bounds,atol=1e-8,rtol=0)
        if same_bounds and Path(native['path']).is_file():
            z=(float(height)-native['translation'][2])/native['scale']
            # Deflection is a world-space geometric tolerance: scale it back
            # into the source CAD coordinate system before curve sampling.
            exact=native_section(native['path'],z,chord_tolerance=max(1e-7,
                                 float(mesh.metadata.get('cad_chord_tolerance',.02))/native['scale']))
            result=Polygon()
            for poly in exact:
                scaled=affine_transform(
                    poly,(native['scale'],0,0,native['scale'],
                          native['translation'][0],native['translation'][1]))
                result=area_region(result.symmetric_difference(area_region(scaled)))
            return result
    options = {}
    if _depths is not None and np.isfinite(height):
        from trimesh.constants import tol

        if len(_depths) == 5:
            z, order, s_min, s_max, prefix_max = _depths
            # Exact O(log N) sweep-line window matching (min - h <= tol) & (max - h >= -tol).
            right = int(np.searchsorted(s_min, height + tol.merge, side='right'))
            left = int(np.searchsorted(prefix_max[:right], height - tol.merge, side='left'))
            local = order[left:right][s_max[left:right] >= height - tol.merge]
            if len(local) > 1:
                local = np.sort(local)
            options = {'local_faces': local, 'cached_dots': z - height}
        else:
            z, minimum, maximum = _depths
            active = (minimum-height <= tol.merge) & (maximum-height >= -tol.merge)
            options = {'local_faces': np.flatnonzero(active), 'cached_dots': z-height}
    path = mesh.section(plane_origin=(0, 0, height), plane_normal=(0, 0, 1), **options)
    if path is None:
        return Polygon()
    result = Polygon()
    for ring in path.discrete:
        if len(ring) < 4 or np.linalg.norm(ring[0]-ring[-1]) > 1e-5:
            recovered = _section_from_edges(mesh, height, options.get('local_faces'))
            if recovered is not None:
                return recovered
            raise PlanningError("OPEN_CONTOUR", "Cross section has an open contour", height=height)
        poly = area_region(make_valid(Polygon(ring[:, :2])))
        result = area_region(result.symmetric_difference(poly))
    return result


def geometry_mesh(geometry: Geometry):
    g = geometry
    if g.kind == "none":
        return None
    if g.kind == "box":
        mesh = trimesh.creation.box(g.size)
    elif g.kind == "cylinder":
        mesh = trimesh.creation.cylinder(g.radius, g.height, sections=48)
    elif g.kind == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=g.radius)
    elif g.kind == "cone":
        # Tool cone points down: tip at offset.z-height, broad end at offset.z.
        mesh = trimesh.creation.cone(g.radius, g.height, sections=32)
        mesh.apply_transform(np.diag([1., 1., -1., 1.]))
    else:
        mesh = read_mesh(g.mesh_path)
    mesh.apply_translation(g.offset)
    return mesh


def mesh_from_polygon(poly, bottom, top):
    import manifold3d as m3d
    contours = [np.asarray(poly.exterior.coords)[:-1], *[np.asarray(r.coords)[:-1] for r in poly.interiors]]
    cross = m3d.CrossSection(contours, m3d.FillRule.EvenOdd)
    solid = cross.extrude(top-bottom).translate((0, 0, bottom))
    raw = solid.to_mesh64()
    return trimesh.Trimesh(np.asarray(raw.vert_properties)[:, :3], np.asarray(raw.tri_verts), process=True)
