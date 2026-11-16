"""Shape-aware alternative to the attributed notebook compatibility solve.

This is new code: a volume-weighted deformation-gradient least-squares energy,
not an extraction from main.ipynb. Every result still needs fold, substrate,
inverse-map, machine-motion and deposited-material checks.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.optimize import minimize


def attachment_distance(original, links, lengths, fixed, positions):
    """Shortest-path extension of the attachment's actual build coordinates.

    Boundary Z is 1-Lipschitz in Euclidean distance, hence also in edge distance.
    A virtual source with nonnegative boundary-Z edge weights retains each
    prescribed boundary value exactly, including nonplanar contact tetrahedra.
    """
    from scipy.sparse.csgraph import dijkstra
    offset=positions[:,2]-positions[:,2].min()
    count=len(original)
    graph=coo_matrix((np.r_[lengths,lengths,offset],
                      (np.r_[links[:,0],links[:,1],np.full(len(fixed),count)],
                       np.r_[links[:,1],links[:,0],fixed])),shape=(count+1,count+1)).tocsr()
    return dijkstra(graph,indices=count,directed=False)[:count]


def geodesic_build_candidate(original, cells, edges, determinants, fixed, positions, audit, max_angle, distance_smoothing=0.):
    """New alternate chart: edge-geodesic distance is the build coordinate.

    A volume-weighted solve aligns the transverse coordinates to its gradient.
    This is only a candidate; every fold, substrate and support gate still runs.
    """
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial.transform import Rotation
    import itertools
    links = np.unique(np.sort(np.vstack([cells[:,[i,j]] for i,j in itertools.combinations(range(4),2)]),axis=1),axis=0)
    lengths = np.linalg.norm(original[links[:,1]]-original[links[:,0]],axis=1)
    graph = coo_matrix((np.r_[lengths,lengths],
                       (np.r_[links[:,0],links[:,1]],np.r_[links[:,1],links[:,0]])),
                       shape=(len(original),len(original))).tocsr()
    audit.checkpoint()
    distance = attachment_distance(original,links,lengths,fixed,positions)
    if not np.isfinite(distance).all():
        return None, {'reason':'Disconnected geodesic coordinate'}
    if distance_smoothing:
        from scipy.sparse import diags,eye
        from scipy.sparse.linalg import spsolve
        conductance=1/np.maximum(lengths,1e-12)**2
        weights=coo_matrix((np.r_[conductance,conductance],
                           (np.r_[links[:,0],links[:,1]],np.r_[links[:,1],links[:,0]])),shape=graph.shape).tocsr()
        laplacian=diags(np.asarray(weights.sum(axis=1)).ravel())-weights
        operator=eye(len(original),format='csr')+distance_smoothing*np.median(lengths)**2*laplacian
        free=np.setdiff1d(np.arange(len(original)),fixed)
        boundary=positions[:,2]-positions[:,2].min()
        distance[free]=spsolve(operator[free][:,free],distance[free]-operator[free][:,fixed]@boundary)
        distance[fixed]=boundary
    gradient = np.linalg.solve(edges.transpose(0,2,1),
                              (distance[cells[:,1:]]-distance[cells[:,0,None]])[...,None])[...,0]
    magnitude = np.linalg.norm(gradient,axis=1)
    if np.any(magnitude < 1e-12):
        return None, {'reason':'Unresolved geodesic gradient'}
    gradient /= magnitude[:,None]
    from .math3d import build_alignment_vectors
    rotations = Rotation.from_rotvec(build_alignment_vectors(gradient,max_angle)).as_matrix()
    solver = GradientDeformation(original,cells,edges,determinants,fixed,positions)
    warped, statistics = solver.solve(rotations,audit)
    if warped is None:
        return None, statistics
    warped[:,2] = distance+float(positions[:,2].min())
    warped[fixed] = positions
    return warped, {'coordinates':statistics,'maximum_distance':float(distance.max()),'distance_smoothing':distance_smoothing}


class GradientDeformation:
    def __init__(self, original, cells, edges, determinants, fixed, positions):
        self.original, self.cells = original, cells
        self.fixed, self.positions = fixed, positions
        self.free = np.setdiff1d(np.arange(len(original)), fixed)
        inverse = np.linalg.inv(edges)
        # F_c = P_c.T @ B_c; the four shape-function gradients sum to zero.
        basis = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
        self.weights = np.sqrt(np.abs(determinants)/6)
        rows = np.broadcast_to(np.arange(len(cells)*3).reshape(-1, 1, 3), basis.shape).ravel()
        columns = np.broadcast_to(cells[:, :, None], basis.shape).ravel()
        operator = coo_matrix(((basis*self.weights[:, None, None]).ravel(), (rows, columns)),
                              shape=(len(cells)*3, len(original))).tocsr()
        free_operator = operator[:, self.free]
        self.scale = np.sqrt(free_operator.multiply(free_operator).sum(axis=0)).A.ravel()
        if np.any(self.scale == 0) or not np.isfinite(self.scale).all():
            raise ValueError("The deformation domain has unconstrained or nonfinite vertices")
        self.operator = free_operator.multiply(1/self.scale).tocsr()
        self.fixed_rhs = operator[:, fixed] @ (positions-original[fixed])

    def solve(self, rotations, audit):
        target = np.transpose(rotations-np.eye(3), (0, 2, 1))*self.weights[:, None, None]
        rhs = target.reshape(-1, 3)-self.fixed_rhs
        warped = self.original.copy()
        warped[self.fixed] = self.positions
        statistics = []
        for coordinate in range(3):
            audit.checkpoint()
            result = lsqr(self.operator, rhs[:, coordinate], atol=1e-9, btol=1e-9, iter_lim=3000)
            statistics.append({"coordinate": coordinate, "status": result[1], "iterations": result[2],
                               "residual_norm": result[3]})
            if result[1] not in (0, 1, 2):
                return None, statistics
            warped[self.free, coordinate] += result[0]/self.scale
        return warped, statistics


def untangle_local(original, cells, determinants, candidate, fixed, audit, movement_limit,
                   max_bad_cells=32, max_vertices=96, max_affected=3000):
    """Bounded least-displacement repair of a small cluster of folded cells.

    New code using SciPy SLSQP, with exact determinant derivatives. All cells
    incident to a changed vertex are constraints, including previously valid
    neighbours; fixed substrate vertices are never optimization variables.
    Acceptance is deliberately left to the full field checks in field.py.
    """
    def edges(points):
        return np.transpose(points[cells[:, 1:]]-points[cells[:, 0, None]], (0, 2, 1))
    bad = np.flatnonzero(np.linalg.det(edges(candidate))/determinants <= .05)
    if not len(bad) or len(bad) > max_bad_cells:
        return None, {"attempted": False, "bad_cells": len(bad)}
    vertices = np.setdiff1d(np.unique(cells[bad]), fixed)
    affected = np.flatnonzero(np.any(np.isin(cells, vertices), axis=1))
    if not len(vertices) or len(vertices) > max_vertices or len(affected) > max_affected:
        return None, {"attempted": False, "vertices": len(vertices), "affected_cells": len(affected)}
    local_cells = cells[affected]
    base = candidate[local_cells].copy()
    lookup = np.full(len(original), -1, dtype=int); lookup[vertices] = np.arange(len(vertices))
    indices = lookup[local_cells]
    selected = indices >= 0
    row, corner = np.where(selected)
    columns = indices[selected, None]*3+np.arange(3)

    def values(delta, jacobian=False):
        audit.checkpoint()
        points = base.copy()
        points[selected] += delta.reshape(-1, 3)[indices[selected]]*movement_limit
        e = np.transpose(points[:, 1:]-points[:, 0, None], (0, 2, 1))
        if not jacobian:
            return np.linalg.det(e)/determinants[affected]-.051
        cofactor = np.stack((np.cross(e[:, :, 1], e[:, :, 2]),
                             np.cross(e[:, :, 2], e[:, :, 0]),
                             np.cross(e[:, :, 0], e[:, :, 1])), axis=2)
        tail = cofactor.transpose(0, 2, 1)/determinants[affected, None, None]
        gradient = np.concatenate((-tail.sum(axis=1, keepdims=True), tail), axis=1)
        jac = np.zeros((len(affected), len(vertices)*3))
        jac[row[:, None], columns] = gradient[row, corner]*movement_limit
        return jac

    result = minimize(lambda delta: .5*np.dot(delta, delta), np.zeros(len(vertices)*3),
                      jac=lambda delta: delta, method="SLSQP", bounds=[(-1., 1.)]*(len(vertices)*3),
                      constraints=[{"type": "ineq", "fun": values, "jac": lambda x: values(x, True)}],
                      options={"maxiter": 150, "ftol": 1e-10})
    correction = result.x.reshape(-1, 3)*movement_limit
    statistics = {"attempted": True, "status": int(result.status), "success": bool(result.success),
                  "iterations": int(result.nit), "affected_cells": len(affected), "vertices": len(vertices),
                  "maximum_correction_mm": float(np.linalg.norm(correction, axis=1).max()),
                  "coordinate_movement_limit_mm": movement_limit}
    if not result.success or not np.isfinite(correction).all() or np.any(values(result.x) < -1e-7):
        return None, statistics
    repaired = candidate.copy(); repaired[vertices] += correction
    return repaired, statistics
