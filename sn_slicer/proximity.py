"""Memory-bounded exact surface-distance predicates over triangle AABBs."""

from .audit import PlanningError
from .performance import timed
import itertools

import numpy as np
from scipy.spatial import cKDTree
from trimesh import bounds as trimesh_bounds
from trimesh import triangles as trimesh_triangles
from trimesh import util as trimesh_util
from trimesh.constants import tol as trimesh_tol
from trimesh.triangles import closest_point

_PAIR_BATCH = 4096
_SMALL_MESH = 128


class SurfaceIndex:
    """Reusable exact nearest-point index with Trimesh's closest-point logic.

    `trimesh.proximity.closest_point` rebuilds a cKDTree over every
    referenced vertex on each call.  A fixed chunk substrate or boundary is
    queried in many batches, so build that tree, the triangle array and face
    normals once.  Candidate selection, exact triangle projection, distance
    ordering and tie-breaking match `trimesh.proximity.closest_point`.
    The mesh must stay unchanged while this index is reused.
    """

    def __init__(self, mesh):
        self.triangles = mesh.triangles.view(np.ndarray)
        self.tree = mesh.triangles_tree
        self.vertices = cKDTree(mesh.vertices[mesh.referenced_vertices])
        self.face_normals = mesh.face_normals
        self._tri_lo = None
        self._tri_hi = None

    def closest_point(self, points, *, filter_sphere=False):
        points = np.asanyarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must be (n,3)!")
        count = len(points)
        if not count:
            return np.empty((0, 3)), np.empty(0), np.empty(0, dtype=np.int64)
        distance_vertex = self.vertices.query(points)[0].reshape((-1, 1))
        distance_vertex += trimesh_tol.merge
        bounds = np.column_stack((points - distance_vertex, points + distance_vertex))
        try:
            hit_ids, hit_counts = self.tree.intersection_v(bounds[:, :3], bounds[:, 3:])
            hit_counts = np.asarray(hit_counts, dtype=np.intp)
            candidates = np.array_split(hit_ids, np.cumsum(hit_counts)[:-1]) if not filter_sphere else None
        except BaseException:
            # Same fallback as trimesh.proximity.nearby_faces.
            candidates = [list(self.tree.intersection(b)) for b in bounds]
            hit_ids = hit_counts = None
        if filter_sphere and hit_ids is not None and len(hit_ids) >= 2048:
            if self._tri_lo is None:
                self._tri_lo = self.triangles.min(axis=1)
                self._tri_hi = self.triangles.max(axis=1)
            tile_idxs = np.repeat(np.arange(count), hit_counts)
            p_rep = points[tile_idxs]
            clamped = np.clip(p_rep, self._tri_lo[hit_ids], self._tri_hi[hit_ids])
            delta_box = p_rep - clamped
            dbox2 = np.einsum('ij,ij->i', delta_box, delta_box)
            # Keep every triangle inside the vertex sphere and any runner-up
            # within trimesh's squared-distance tie-break margin.
            r2 = (distance_vertex[:, 0] ** 2 + 2.0 * trimesh_tol.merge) * (1.0 + 1e-12) + 1e-16
            keep = dbox2 <= r2[tile_idxs]
            f_counts = np.bincount(tile_idxs[keep], minlength=count)
            if np.all(f_counts > 0):
                all_candidates = hit_ids[keep]
                tile_idxs = tile_idxs[keep]
                lengths = f_counts.tolist()
            else:
                all_candidates = hit_ids
                lengths = hit_counts.tolist()
        elif filter_sphere and hit_ids is not None:
            all_candidates = hit_ids
            lengths = hit_counts.tolist()
            tile_idxs = np.repeat(np.arange(count), hit_counts)
        else:
            lengths = list(map(len, candidates))
            all_candidates = np.concatenate(candidates)
            tile_idxs = np.repeat(np.arange(count), lengths)
        query_point = points[tile_idxs, :]
        query_tri = self.triangles[all_candidates]
        query_close = closest_point(query_tri, query_point)
        query_group = np.cumsum(lengths)[:-1]
        query_vector = query_point - query_close
        query_distance = trimesh_util.diagonal_dot(query_vector, query_vector)
        qds = np.array_split(query_distance, query_group)
        idxs = np.int32([qd.argsort()[:2] if len(qd) > 1 else [0, 0] for qd in qds])
        idxs[1:] += query_group.reshape(-1, 1)
        two_points = query_close[idxs]
        two_dists = query_distance[idxs]
        two_candidates = all_candidates[idxs]
        result_close = query_close[idxs[:, 0]]
        result_tid = two_candidates[:, 0]
        result_distance = two_dists[:, 0]
        check_distance = np.ptp(two_dists, axis=1) < trimesh_tol.merge
        check_magnitude = np.all(np.abs(two_dists) > trimesh_tol.merge, axis=1)
        c_mask = np.bitwise_and(check_distance, check_magnitude)
        if c_mask.any():
            normals = self.face_normals[two_candidates[c_mask]]
            vectors = query_vector[idxs[c_mask]] / two_dists[c_mask].reshape(-1, 2, 1) ** 0.5
            dots = (normals * vectors).sum(axis=2)
            c_idxs = dots.argmax(axis=1)
            result_tid[c_mask] = two_candidates[c_mask, c_idxs]
            result_distance[c_mask] = two_dists[c_mask, c_idxs]
            result_close[c_mask] = two_points[c_mask, c_idxs]
        result_distance **= 0.5
        return result_close, result_distance, result_tid


def indexed_parent(parent):
    """Privately rebuild an incomplete restored parent index before contact queries."""
    if len(parent.faces) and len(parent.triangles_tree) != len(parent.faces):
        parent = parent.copy(include_cache=False, include_visual=False)
        if len(parent.triangles_tree) != len(parent.faces):
            raise PlanningError('FIELD_DOMAIN_RECOVERY', 'Incomplete parent triangle index',
                                phase='geometry_preparation', machine_printability='undetermined',
                                kinematics_evaluated=False)
    return parent


def _record_contacts(result, points, triangles, point_ids, face_ids, threshold, inclusive):
    locations = closest_point(triangles[face_ids], points[point_ids])
    delta = locations-points[point_ids]
    distances = np.einsum('ij,ij->i', delta, delta)
    hits = distances <= threshold if inclusive else distances < threshold
    result[point_ids[hits]] = True


@timed('collision.surface_contacts')
def surface_contacts(mesh, points, tolerance, checkpoint=lambda: None, inclusive=False):
    """Exact triangle distance after conservative AABB rejection.

    Vectorize candidate-pair evaluations in bounded blocks. Small meshes can
    use the same box predicate directly, avoiding per-point R-tree calls.
    The point/triangle pairing and strict/inclusive threshold are unchanged.
    """
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Surface contact requires finite three-dimensional points')
    if not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('Surface contact tolerance must be finite and nonnegative')
    result=np.zeros(len(points),dtype=bool)
    if not len(points) or not len(mesh.faces):return result
    if tolerance == 0 and not inclusive:return result
    bounds=mesh.bounds
    eligible=np.flatnonzero(np.all((points>=bounds[0]-tolerance)&(points<=bounds[1]+tolerance),axis=1))
    if not len(eligible):return result
    triangles=mesh.triangles
    threshold=tolerance*tolerance
    if len(triangles)<=_SMALL_MESH:
        low, high = triangles.min(axis=1), triangles.max(axis=1)
        step=max(1,_PAIR_BATCH//len(triangles))
        for start in range(0,len(eligible),step):
            ids=eligible[start:start+step]
            for _ in ids:checkpoint()
            p=points[ids,None,:]
            mask=((p+tolerance>=low)&(p-tolerance<=high)).all(axis=2)
            rows,faces=np.nonzero(mask)
            if len(rows):_record_contacts(result,points,triangles,ids[rows],faces,threshold,inclusive)
        return result
    verts = getattr(mesh, 'vertices', None)
    if len(eligible) >= 256 and verts is not None and len(verts):
        from scipy.spatial import cKDTree
        vtree = cKDTree(verts)
        dist, vidx = vtree.query(points[eligible], distance_upper_bound=np.nextafter(tolerance, np.inf))
        found = np.isfinite(dist)
        if found.any():
            cand_rows = eligible[found]
            delta = verts[vidx[found]] - points[cand_rows]
            sq = np.einsum('ij,ij->i', delta, delta)
            hits = sq <= threshold if inclusive else sq < threshold
            if hits.any():
                result[cand_rows[hits]] = True
                eligible = eligible[~result[eligible]]
                if not len(eligible):
                    return result
    tree=mesh.triangles_tree
    bulk = getattr(tree, 'intersection_v', None)
    if bulk is not None and len(eligible) >= 64:
        for start in range(0, len(eligible), 2048):
            checkpoint()
            block_ids = eligible[start:start+2048]
            block_pts = points[block_ids]
            face_hits, counts = bulk(block_pts - tolerance, block_pts + tolerance)
            if len(face_hits):
                pt_idx = np.repeat(block_ids, counts.astype(np.intp))
                for pstart in range(0, len(face_hits), _PAIR_BATCH):
                    pend = pstart + _PAIR_BATCH
                    _record_contacts(result, points, triangles, pt_idx[pstart:pend],
                                     face_hits[pstart:pend], threshold, inclusive)
                    checkpoint()
        return result
    point_ids=np.empty(_PAIR_BATCH,dtype=np.intp)
    face_ids=np.empty(_PAIR_BATCH,dtype=np.intp)
    used=0
    for index in eligible:
        checkpoint()
        point=points[index]
        candidates=iter(tree.intersection(tuple(point-tolerance)+tuple(point+tolerance)))
        while not result[index]:
            ids=np.fromiter(itertools.islice(candidates,_PAIR_BATCH-used),dtype=np.intp)
            if not len(ids):break
            end=used+len(ids)
            point_ids[used:end]=index;face_ids[used:end]=ids;used=end
            if used==_PAIR_BATCH:
                _record_contacts(result,points,triangles,point_ids,face_ids,threshold,inclusive)
                used=0
                checkpoint()
    if used:_record_contacts(result,points,triangles,point_ids[:used],face_ids[:used],threshold,inclusive)
    return result


def closed_membership(mesh, points, audit):
    """Return inside flags and a resolution mask (None on native success).

    A singular ray on a closed oriented mesh falls back to signed winding.
    For off-surface probes only. Unresolved values cannot prove either side.
    """
    try:
        with np.errstate(divide='raise', invalid='raise', over='raise'):
            return mesh.contains(points), None
    except FloatingPointError:
        pass

    inside = np.zeros(len(points), dtype=bool)
    resolved = np.zeros(len(points), dtype=bool)
    if not mesh.is_volume:
        return inside, resolved
    triangles = mesh.triangles
    if 1 < len(points) <= 16 and len(mesh.vertices) <= len(triangles) <= 4096:
        # A whole mesh fits one winding reduction. Preserve native face
        # order, and normalize each shared vertex direction once per probe.
        vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        points = np.asarray(points)
        unique = {}
        for i, point in enumerate(points):
            unique.setdefault(point.tobytes(), []).append(i)
        groups = list(unique.values())
        step = max(1, 8192 // len(triangles))
        for start in range(0, len(groups), step):
            if audit is not None:
                audit.checkpoint()
            block = groups[start:start+step]
            rays = vertices[None] - points[[row[0] for row in block], None, :]
            lengths = np.linalg.norm(rays, axis=2)
            if not np.isfinite(lengths).all() or np.any(lengths == 0):
                # A zero ray may belong to an unused vertex. Re-evaluate
                # only referenced triangles using the ordinary block path.
                inside.fill(False)
                resolved.fill(False)
                break
            directions = rays / lengths[..., None]
            a, b, c = np.take(directions, faces, axis=1).transpose(2, 0, 1, 3)
            numerator = np.einsum('ijk,ijk->ij', a, np.cross(b, c))
            denominator = (1 + np.einsum('ijk,ijk->ij', a, b)
                           + np.einsum('ijk,ijk->ij', b, c)
                           + np.einsum('ijk,ijk->ij', c, a))
            singular = np.any((np.abs(numerator) <= 1e-14) & (denominator <= 1e-14), axis=1)
            winding = np.arctan2(numerator, denominator).sum(axis=1) / (2*np.pi)
            for ids, bad, value in zip(block, singular, winding):
                if not bad:
                    inside[ids] = abs(value - 1.) <= 1e-8
                    resolved[ids] = inside[ids[0]] or abs(value) <= 1e-8
        else:
            return inside, resolved
    for i, point in enumerate(points):
        total = 0.
        for first in range(0, len(triangles), 4096):
            if audit is not None:
                audit.checkpoint()
            rays = triangles[first:first+4096] - point
            lengths = np.linalg.norm(rays, axis=2)
            if not np.isfinite(lengths).all() or np.any(lengths == 0):
                break
            a, b, c = (rays / lengths[..., None]).transpose(1, 0, 2)
            # Signed solid angle of a triangle is twice this atan2.
            numerator = np.einsum('ij,ij->i', a, np.cross(b, c))
            denominator = (1 + np.einsum('ij,ij->i', a, b)
                           + np.einsum('ij,ij->i', b, c)
                           + np.einsum('ij,ij->i', c, a))
            if np.any((np.abs(numerator) <= 1e-14) & (denominator <= 1e-14)):
                break
            total += np.arctan2(numerator, denominator).sum()
        else:
            winding = total / (2*np.pi)
            inside[i] = abs(winding - 1.) <= 1e-8
            resolved[i] = inside[i] or abs(winding) <= 1e-8
    return inside, resolved


def ray_membership(mesh, points, audit):
    """Closed-mesh membership with thin near-axis rays and exact fallback.

    Trimesh's default diagonal ray has a wide AABB and intersects many
    unrelated triangles.  A ray nearly along the longest mesh axis has a
    narrow AABB.  Hits near triangle edges or nonfinite locations retry the
    remaining axes and then defer to closed_membership, which retains the
    native ray and signed-winding fallback.
    """
    points = np.asarray(points, dtype=float)
    if not len(points):
        return np.zeros(0, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or not mesh.is_volume:
        return closed_membership(mesh, points, audit)[0]
    try:
        inside = np.zeros(len(points), dtype=bool)
        pending = np.flatnonzero(trimesh_bounds.contains(mesh.bounds, points))
        extent = np.asarray(mesh.bounds[1], dtype=float) - np.asarray(mesh.bounds[0], dtype=float)
        triangles = mesh.triangles
        for axis in np.argsort(-extent, kind='stable'):
            if not len(pending):
                break
            if audit is not None:
                audit.checkpoint()
            direction = np.full(3, 1e-4)
            direction[int(axis)] = 1.
            direction /= np.linalg.norm(direction)
            block = points[pending]
            count = len(block)
            origins = np.vstack((block, block))
            directions = np.vstack((np.broadcast_to(direction, (count, 3)),
                                    np.broadcast_to(-direction, (count, 3))))
            locations, ray_ids, triangle_ids = mesh.ray.intersects_location(
                origins, directions, multiple_hits=True)
            bad = np.zeros(count, dtype=bool)
            if len(ray_ids):
                finite = np.isfinite(locations).all(axis=1)
                if not finite.all():
                    bad[np.unique(ray_ids[~finite] % count)] = True
                    locations, ray_ids, triangle_ids = locations[finite], ray_ids[finite], triangle_ids[finite]
            if len(ray_ids):
                barycentric = trimesh_triangles.points_to_barycentric(triangles[triangle_ids], locations)
                near_edge = (~np.isfinite(barycentric).all(axis=1)
                             | np.any((barycentric < 1e-8) | (barycentric > 1-1e-8), axis=1))
                if near_edge.any():
                    bad[np.unique(ray_ids[near_edge] % count)] = True
                ray_ids = ray_ids[~bad[ray_ids % count]]
            hits = np.bincount(ray_ids, minlength=2*count).reshape(2, count)
            parity = (hits % 2) == 1
            agree = parity[0] == parity[1]
            one_free = (hits == 0).any(axis=0)
            decided = (~bad) & (agree | one_free)
            values = np.zeros(count, dtype=bool)
            values[agree] = parity[0][agree]
            inside[pending[decided]] = values[decided]
            pending = pending[~decided]
        if len(pending):
            inside[pending] = closed_membership(mesh, points[pending], audit)[0]
        return inside
    except PlanningError:
        raise
    except Exception:
        return closed_membership(mesh, points, audit)[0]
