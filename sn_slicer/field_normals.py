"""Continuous vertex normals constrained to advance every incident layer chart."""
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, minimize
from .math3d import unit
from .normal_conditioning import condition_forward_normals, incident_cell_index
from .performance import timed


def _forward_cone(adjacent):
    arguments = dict(A_ub=np.column_stack((-adjacent, np.ones(len(adjacent)))),
                     b_ub=np.zeros(len(adjacent)), bounds=[(-1, 1)]*3+[(0, 1)],
                     method='highs')
    objective = [0., 0., 0., -1.]
    return _solve_forward_lp(objective, **arguments)


def _solve_forward_lp(objective, **arguments):
    # Small programs. Starting a native scheduler with every available
    # core for each geometry worker is disproportionately expensive.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r"Unrecognized options detected: .*threads",
                                category=OptimizeWarning)
        result = linprog(objective, options={'threads': 1}, **arguments)
    if result.status == 4:
        # A host may already have initialized HiGHS with a different thread
        # count. Retry its default configuration on an internal solver error.
        result = linprog(objective, **arguments)
    return result


def _forward_conflict(vertex, ids, adjacent, result):
    """Check an optional LP dual witness independently of solver status."""
    marginals = getattr(getattr(result, 'ineqlin', None), 'marginals', None)
    if marginals is None:
        return None
    weights = -np.asarray(marginals, dtype=float)
    if weights.shape != (len(ids),) or not np.isfinite(weights).all():
        return None
    active = weights > 0.
    if not active.any():
        return None
    weights = weights[active]
    weights /= weights.max()
    weights /= weights.sum()
    # For any unit direction, the minimum incident dot product is at
    # most its weighted mean, bounded by the weighted vector's norm.
    subset = np.asarray(adjacent[active], dtype=float)
    residual = np.linalg.norm(weights @ subset)
    padding = 32*np.finfo(float).eps*len(weights)*max(1., np.abs(subset).max())
    bound = float(residual + padding)
    if not bound < 1e-6:
        return None
    return dict(vertex=int(vertex), cells=ids[active].tolist(),
                weights=weights.tolist(), cosine_upper_bound=bound)


def cell_shape_quality(vertices, cells):
    """Scale-invariant tetrahedron shape quality in (0, ~0.3].

    quality = |det(edge matrix)| / (longest edge * sum of the three face
    parallelogram areas).  Regular tetrahedra are about 0.24; slivers with
    near-duplicate vertices approach zero.  This is a geometric reliability
    for normal conditioning only, not an acceptance threshold.
    """
    edges=np.transpose(vertices[cells[:,1:]]-vertices[cells[:,0,None]],(0,2,1))
    determinant=np.abs(np.linalg.det(edges))
    longest=np.linalg.norm(edges,axis=1).max(axis=1)
    faces=(np.linalg.norm(np.cross(edges[:,:,0],edges[:,:,1]),axis=1)
           +np.linalg.norm(np.cross(edges[:,:,0],edges[:,:,2]),axis=1)
           +np.linalg.norm(np.cross(edges[:,:,1],edges[:,:,2]),axis=1))
    denominator=longest*faces
    quality=np.zeros(len(cells))
    valid=denominator>1e-15
    quality[valid]=determinant[valid]/denominator[valid]
    return quality


@timed('field.vertex_normals')
def coherent_vertex_normals(vertices,cells,normals,weights,quality=None):
    averaged=np.zeros_like(vertices)
    vertex_weights=np.zeros(len(vertices))
    for corner in range(4):
        np.add.at(averaged,cells[:,corner],normals*weights[:,None])
        np.add.at(vertex_weights,cells[:,corner],weights)
    used=vertex_weights>0
    # Exact opposing contributions can cancel. Keep a zero proposal for the
    # forward-cone solver rather than raising a generic normalization error.
    values=averaged[used]/vertex_weights[used,None]
    resolved=np.linalg.norm(values,axis=1)>1e-12
    values[resolved]=unit(values[resolved]);values[~resolved]=0.
    averaged[used]=values
    dots=np.einsum('ij,ikj->ik',normals,averaged[cells])
    failing=np.unique(cells[dots<=1e-6])
    repaired=0;conflicts=[]
    incidence=incident_cell_index(cells,len(vertices)) if len(failing) else None
    for vertex in failing:
        order,offsets=incidence
        # Stable ordering matches the old full-cell membership mask; unique
        # also preserves one occurrence per cell for repeated corner indices.
        ids=np.unique(order[offsets[vertex]:offsets[vertex+1]])
        adjacent=normals[ids]
        # Find whether the incident normals share a strict hemisphere. The
        # margin makes normalization safe and rejects an empty forward cone.
        result = _forward_cone(adjacent)
        if not result.success or result.x[3]<=1e-6:
            witness = _forward_conflict(vertex, ids, adjacent, result)
            if witness is not None:
                conflicts.append(witness)
            continue
        margin=min(.05,result.x[3]*.5)
        goal=averaged[vertex].copy()
        close=minimize(lambda v:.5*np.sum((v-goal)**2),result.x[:3],jac=lambda v:v-goal,
                       constraints={'type':'ineq','fun':lambda v:adjacent@v-margin,'jac':lambda v:adjacent},
                       bounds=[(-1,1)]*3,method='SLSQP',options={'ftol':1e-10,'maxiter':100})
        value=close.x if close.success and np.all(adjacent@close.x>=margin-1e-8) else result.x[:3]
        value/=np.linalg.norm(value)
        if np.min(adjacent@value)<=1e-6:
            continue
        averaged[vertex]=value;repaired+=1
    averaged,conditioned=condition_forward_normals(vertices,cells,normals,averaged,incidence,quality)
    dots=np.einsum('ij,ikj->ik',normals,averaged[cells])
    unresolved=np.unique(cells[dots<=1e-6]).tolist()
    unresolved_set = set(unresolved)
    return averaged,{'forward_conflicts':[w for w in conflicts if w['vertex'] in unresolved_set],
                     'constrained_vertices':repaired,'conditioning_improvements':conditioned,
                     'unresolved_vertices':unresolved,'minimum_forward_normal_cosine':float(dots.min())}


def propose_forward_heights(original, cells, warped, fixed, conflicts, minimum_z, limit, *, anchor=False):
    """Propose a bounded chart-height edit. Caller must inspect the full field."""
    if not conflicts or len(conflicts)>8 or limit<=0:
        return None
    centers = [row['vertex'] for row in conflicts]
    star = np.isin(cells,centers).any(axis=1)
    vertices = np.unique(cells[star])
    if anchor:
        if not len(fixed) or not np.all(warped[fixed,2]==minimum_z):
            return None
        below = np.flatnonzero(warped[:,2]<minimum_z)
        if not len(below) or np.any(minimum_z-warped[below,2]>limit):
            return None
        vertices = np.union1d(vertices,below)
    free = np.setdiff1d(vertices,fixed)
    if not 0<len(free)<=64:
        return None
    affected = np.isin(cells,free).any(axis=1)
    if affected.sum()>2048 or np.any(star & ~affected):
        return None
    local = cells[affected]
    incidence = (local[:,:,None]==free).astype(float)
    delta = incidence[:,1:]-incidence[:,:1]
    source = original[local[:,1:]]-original[local[:,0,None]]
    edges = warped[local[:,1:]]-warped[local[:,0,None]]
    det = np.linalg.det(source)
    if not np.isfinite(det).all() or np.any(det==0):
        return None
    # With x and y fixed, det([x y z]) = (x cross y) dot z.
    # Every affected ratio is affine in the free height corrections.
    derivative = np.einsum('ij,ijk->ik',np.cross(edges[:,:,0],edges[:,:,1]),delta)/det[:,None]
    ratios = np.linalg.det(edges)/det
    selected = star[affected]
    # For row edges E, E grad(h) = edge height differences. Seek a
    # common positive derivative along the chart z axis in the star.
    try:
        gradient = np.linalg.solve(source[selected],np.concatenate(
            (edges[selected,:,2:3],delta[selected]),axis=2))[:,2,:]
    except np.linalg.LinAlgError:
        return None
    matrix = np.vstack((gradient[:,1:],derivative))
    rhs = np.r_[.01-gradient[:,0],.05001-ratios]
    if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
        return None
    n = len(free)
    # For a flattened attachment the deepest low vertex can dominate
    # the maximum displacement. Minimize the sum there to avoid unrelated
    # edits of the same magnitude elsewhere in the chart.
    slack = np.eye(n) if anchor else np.ones((n,1))
    count = slack.shape[1]
    constraints = np.vstack((np.c_[np.zeros((len(matrix),count)),-matrix],
                             np.c_[-slack,np.eye(n)],np.c_[-slack,-np.eye(n)]))
    bounds = [(0.,limit)]*count+[(max(minimum_z-z,-limit),limit) for z in warped[free,2]]
    result = _solve_forward_lp(np.r_[np.ones(count),np.zeros(n)], A_ub=constraints,
                               b_ub=np.r_[-rhs,np.zeros(2*n)], bounds=bounds, method='highs')
    if not result.success or not np.isfinite(result.x).all():
        return None
    candidate = warped.copy()
    candidate[free,2] += result.x[count:]
    movement = float(np.max(np.abs(candidate[free,2]-warped[free,2])))
    if not 0.<movement<=limit or candidate[free,2].min()<minimum_z:
        return None
    return candidate,dict(vertices=n,affected_cells=len(local),maximum_height_change_mm=movement)
