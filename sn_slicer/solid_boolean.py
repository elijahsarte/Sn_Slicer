"""Double-precision Manifold operations for shared chunk boundaries.

trimesh's generic Manifold adapter currently converts vertices to float32.
Repeated rotated cuts need Mesh64 to keep both sides of an attachment aligned.
"""
import numpy as np
import trimesh
from manifold3d import Error, Manifold, Mesh64


def manifold_solid(mesh):
    return Manifold(Mesh64(vert_properties=np.array(mesh.vertices, dtype=np.float64, order="C", copy=True),
                           tri_verts=np.array(mesh.faces, dtype=np.uint64, order="C", copy=True)))


def intersection_volume(first, second):
    """Measure a common interior on the original, unsimplified solids."""
    result = first ^ second
    if result.status() != Error.NoError:
        raise ValueError(f"Solid intersection failed: {result.status()}")
    volume = float(result.volume())
    if not np.isfinite(volume):
        raise ValueError("Solid intersection volume is nonfinite")
    return abs(volume)


def exact_boolean(meshes, operation):
    """Evaluate a Boolean without simplifying coincident partition surfaces.

    Simplification can move a shared cut face by enough to create sliver
    solids and a nonzero volume error. Exact double-precision operands keep
    the interface coordinates identical; zero-area artifacts are removed by
    the caller's existing branch-volume filter.
    """
    solids = [manifold_solid(mesh) for mesh in meshes]
    if any(solid.status() != Error.NoError for solid in solids):
        raise ValueError(f"Invalid solid for {operation}")
    result = solids[0]
    for solid in solids[1:]:
        result = result+solid if operation == "union" else result-solid if operation == "difference" else result ^ solid
    if result.status() != Error.NoError:
        raise ValueError(f"Solid {operation} failed: {result.status()}")
    output = result.to_mesh64()
    return trimesh.Trimesh(np.asarray(output.vert_properties)[:, :3], np.asarray(output.tri_verts), process=False)


def boolean(meshes, operation):
    solids = []
    for mesh in meshes:
        solid = manifold_solid(mesh)
        if solid.status() != Error.NoError:
            raise ValueError(f"Invalid solid for {operation}: {solid.status()}")
        # Eliminate numerical sliver edges before they seed a later cut.
        # Manifold bounds surface motion by this 0.1-nanometre tolerance.
        solids.append(solid.simplify(1e-7))
    result = solids[0]
    for solid in solids[1:]:
        result = result+solid if operation == "union" else result-solid if operation == "difference" else result ^ solid
    if result.status() != Error.NoError:
        raise ValueError(f"Solid {operation} failed: {result.status()}")
    output = result.simplify(1e-7).to_mesh64()
    return trimesh.Trimesh(np.asarray(output.vert_properties)[:, :3], np.asarray(output.tri_verts), process=False)


def simplify_boundary(mesh, tolerance):
    solid = Manifold(Mesh64(vert_properties=np.array(mesh.vertices, dtype=np.float64, copy=True),
                            tri_verts=np.array(mesh.faces, dtype=np.uint64, copy=True)))
    if solid.status() != Error.NoError:
        raise ValueError(f"Cannot condition invalid solid: {solid.status()}")
    raw = solid.simplify(tolerance).to_mesh64()
    return trimesh.Trimesh(np.array(raw.vert_properties)[:, :3], np.array(raw.tri_verts), process=False)
