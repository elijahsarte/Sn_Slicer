"""Memory-bounded exact surface-distance predicates over triangle AABBs."""

from .performance import timed
import itertools

import numpy as np
from trimesh.triangles import closest_point

_PAIR_BATCH = 4096
_SMALL_MESH = 128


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
    tree=mesh.triangles_tree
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
