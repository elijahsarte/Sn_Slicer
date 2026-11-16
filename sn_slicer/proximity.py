"""Memory-bounded exact surface-distance predicates over the mesh R-tree."""
import itertools

import numpy as np
from trimesh.triangles import closest_point


def surface_contacts(mesh, points, tolerance, checkpoint=lambda: None, inclusive=False):
    """Test distance to triangles without constructing all point/face pairs.

    Any triangle within Euclidean distance t has an AABB intersecting the
    point's t-wide coordinate box. Thus the tree rejection is conservative;
    Trimesh computes the exact point-on-triangle distance on retained faces.
    This is new code; it does not change the slicer's contact tolerance.
    """
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Surface contact requires finite three-dimensional points')
    if not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('Surface contact tolerance must be finite and nonnegative')
    result=np.zeros(len(points),dtype=bool)
    if not len(points) or not len(mesh.faces):return result
    eligible=np.all((points>=mesh.bounds[0]-tolerance)&(points<=mesh.bounds[1]+tolerance),axis=1)
    triangles=mesh.triangles;tree=mesh.triangles_tree
    threshold=tolerance*tolerance
    for index in np.flatnonzero(eligible):
        checkpoint()
        point=points[index]
        candidates=iter(tree.intersection(tuple(point-tolerance)+tuple(point+tolerance)))
        while True:
            ids=np.fromiter(itertools.islice(candidates,2048),dtype=np.int64)
            if not len(ids):break
            locations=closest_point(triangles[ids],np.broadcast_to(point,(len(ids),3)))
            distances=np.einsum('ij,ij->i',locations-point,locations-point)
            hit=np.any(distances<=threshold) if inclusive else np.any(distances<threshold)
            if hit:result[index]=True;break
    return result
