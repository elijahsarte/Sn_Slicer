from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.geometry import GeometryCollection, Polygon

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
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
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


def section(mesh, height):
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
            result=GeometryCollection()
            for poly in exact:
                scaled=affine_transform(
                    poly,(native['scale'],0,0,native['scale'],
                          native['translation'][0],native['translation'][1]))
                result=result.symmetric_difference(scaled)
            return result
    path = mesh.section(plane_origin=(0, 0, height), plane_normal=(0, 0, 1))
    if path is None:
        return GeometryCollection()
    result = GeometryCollection()
    for ring in path.discrete:
        if len(ring) < 4 or np.linalg.norm(ring[0]-ring[-1]) > 1e-5:
            raise PlanningError("OPEN_CONTOUR", "Cross section has an open contour", height=height)
        poly = make_valid(Polygon(ring[:, :2]))
        result = result.symmetric_difference(poly)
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


def demo_mesh(kind="mushroom"):
    if kind == "cylinder":
        mesh = trimesh.creation.cylinder(radius=8, height=8, sections=64)
        mesh.apply_translation((0, 0, 4))
        return mesh
    if kind == "cube":
        mesh = trimesh.creation.box((12, 12, 8))
        mesh.apply_translation((0, 0, 4))
        return mesh
    base = trimesh.creation.box((12, 12, 12))
    base.apply_translation((0, 0, 6))
    if kind == "mushroom":
        top = trimesh.creation.box((12, 28, 6))
        top.apply_translation((0, 0, 15))
        return trimesh.boolean.union([base, top], engine="manifold")
    # Thick hook, extruded along X. The inner and outer curves remain faceted
    # only at the imported mesh's chord resolution, never fitted to a new shape.
    a = np.linspace(np.pi, -np.pi/2, 49)
    outer = np.column_stack((5+10*np.cos(a), 18+10*np.sin(a)))
    inner = np.column_stack((5+5*np.cos(a[::-1]), 18+5*np.sin(a[::-1])))
    p = Polygon(np.vstack((outer, inner)))
    hook = mesh_from_polygon(p, -3, 3)
    hook.vertices = hook.vertices[:, [2, 0, 1]]
    foot = trimesh.creation.box((12, 12, 4)); foot.apply_translation((0, 0, 2))
    stem = trimesh.creation.box((6, 5, 14)); stem.apply_translation((0, -2.5, 11))
    return trimesh.boolean.union([foot, stem, hook], engine="manifold")
