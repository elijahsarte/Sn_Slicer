"""Geometry-only eligibility for terminal constant-section attached subdomains.

The eventual mesh partition is exact and volume-checked by core_staging;
this pure predicate selects a cut inside a fully proven homogeneous slab.
It never depends on a particular model, geometric primitive or axis count.
"""
import numpy as np


def terminal_cap_directions(mesh, existing, tolerance, *, limit=8):
    """Propose outward extreme face normals for tilted constant-section tips."""
    normals = np.asarray(mesh.face_normals)
    _, representatives, groups = np.unique(np.round(normals, 8), axis=0, return_index=True, return_inverse=True)
    areas = np.bincount(groups, weights=mesh.area_faces)
    candidates = []
    for group in np.argsort(-areas, kind='stable')[:3*limit]:
        normal = normals[representatives[group]]
        if not areas[group] or any(normal @ prior > 1.-1e-10 for prior in existing):
            continue
        # A terminal cap must lie on the outward extreme plane in this
        # direction. The existing full section proof still decides acceptance.
        face_heights = mesh.triangles[groups == group] @ normal
        if not np.any(np.min(face_heights, axis=1) >= np.max(mesh.vertices @ normal)-tolerance):
            continue
        candidates.append(normal)
        if len(candidates) == limit:
            break
    return candidates


def terminal_prism_cut(regions, bounds, support_points, layer_height, surface_tolerance):
    low,high=map(float,bounds)
    h=float(layer_height)
    support=np.asarray(support_points,dtype=float)
    if h<=0 or high<=low:
        return None
    for region in sorted(regions,key=lambda r:r.bottom,reverse=True):
        if (region.top < high-surface_tolerance*4 or
                region.bottom < low+h*2 or
                region.top-region.bottom < h*5):
            continue
        cut=float(region.bottom+h)
        if cut >= high-h*3:
            continue
        if support.size and float(np.max(support[:,2])) >= cut-h*.5:
            continue
        return region,cut
    return None
