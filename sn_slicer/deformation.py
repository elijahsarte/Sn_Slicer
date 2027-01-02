"""Shape-aware alternative to the attributed notebook compatibility solve.

This is new code: a volume-weighted deformation-gradient least-squares energy,
not an extraction from main.ipynb. Every result still needs fold, substrate,
inverse-map, machine-motion and deposited-material checks.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsqr
from scipy.optimize import OptimizeResult, minimize

from .performance import timed


# Optimize small disconnected repairs first. The dense matrix size counts
# constraint rows times scalar displacement variables, independent of topology.
# SLSQP also pays a dense inequality-constraint QP per iteration, so medium
# repairs above this product can take tens of seconds in one chart candidate.
_LARGE_REPAIR_MATRIX = 45_000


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


@timed('field.attachment_coordinate')
def attachment_coordinate(original, cells, fixed, positions, audit):
    """Reuse the unmodified shortest paths and smoothing operator on one chart."""
    import itertools
    from scipy.sparse import diags, eye
    from scipy.sparse.linalg import spsolve

    audit.checkpoint()
    links = np.unique(np.sort(np.vstack([cells[:,[i,j]] for i,j in itertools.combinations(range(4),2)]),axis=1),axis=0)
    lengths = np.linalg.norm(original[links[:,1]]-original[links[:,0]],axis=1)
    distance = attachment_distance(original,links,lengths,fixed,positions)
    finite = np.isfinite(distance).all()
    laplacian = free = boundary = scale = None

    def candidate(distance_smoothing):
        nonlocal laplacian, free, boundary, scale
        audit.checkpoint()
        if not distance_smoothing or not finite:
            return distance
        if laplacian is None:
            conductance = 1/np.maximum(lengths, 1e-12)**2
            weights = coo_matrix((np.r_[conductance, conductance],
                                  (np.r_[links[:, 0], links[:, 1]], np.r_[links[:, 1], links[:, 0]])),
                                 shape=(len(original), len(original))).tocsr()
            laplacian = diags(np.asarray(weights.sum(axis=1)).ravel())-weights
            free = np.setdiff1d(np.arange(len(original)), fixed)
            boundary = positions[:, 2]-positions[:, 2].min()
            scale = np.median(lengths)**2
        operator = eye(len(original), format='csr')+distance_smoothing*scale*laplacian
        smoothed = distance.copy()
        smoothed[free] = spsolve(operator[free][:, free], distance[free]-operator[free][:, fixed]@boundary)
        smoothed[fixed] = boundary
        return smoothed

    return candidate


@timed('field.geodesic_candidate')
def geodesic_build_candidate(original, cells, edges, determinants, fixed, positions, audit, max_angle,
                             distance_smoothing=0., gradient_solver=None, *, coordinate=None):
    """New alternate chart: edge-geodesic distance is the build coordinate.

    A volume-weighted solve aligns the transverse coordinates to its gradient.
    Every fold, substrate and support gate still runs.
    """
    from scipy.spatial.transform import Rotation

    if coordinate is None:
        coordinate = attachment_coordinate(original, cells, fixed, positions, audit)
    distance = coordinate(distance_smoothing)
    if not np.isfinite(distance).all():
        return None, {'reason':'Disconnected geodesic coordinate'}
    gradient = np.linalg.solve(edges.transpose(0,2,1),
                              (distance[cells[:,1:]]-distance[cells[:,0,None]])[...,None])[...,0]
    magnitude = np.linalg.norm(gradient,axis=1)
    if np.any(magnitude < 1e-12):
        return None, {'reason':'Unresolved geodesic gradient'}
    gradient /= magnitude[:,None]
    from .math3d import build_alignment_vectors
    rotations = Rotation.from_rotvec(build_alignment_vectors(gradient,max_angle)).as_matrix()
    solver = (gradient_solver if gradient_solver is not None else
              GradientDeformation(original,cells,edges,determinants,fixed,positions))
    warped, statistics = solver.solve(rotations,audit)
    if warped is None:
        return None, statistics
    warped[:,2] = distance+float(positions[:,2].min())
    warped[fixed] = positions
    return warped, {'coordinates':statistics,'maximum_distance':float(distance.max()),'distance_smoothing':distance_smoothing}


class GradientDeformation:
    def __init__(self, original, cells, edges, determinants, fixed, positions, *, direct=False):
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
        self.direct = None
        self._direct_attempted = False
        self._solve_calls = 0
        self._prev_x = [None, None, None]
        self._prev_b = [None, None, None]
        self._prev_bsq = [0., 0., 0.]
        if direct:
            from .field_operators import DirectLeastSquares
            self.direct = DirectLeastSquares(self.operator)
            self._direct_attempted = True

    @timed('field.gradient_fit')
    def solve(self, rotations, audit):
        self._solve_calls += 1
        if self.direct is None and not self._direct_attempted and self._solve_calls >= 2:
            from .field_operators import DirectLeastSquares
            self._direct_attempted = True
            candidate_direct = DirectLeastSquares(self.operator)
            if candidate_direct.factor is not None:
                self.direct = candidate_direct
        target = np.transpose(rotations-np.eye(3), (0, 2, 1))*self.weights[:, None, None]
        rhs = target.reshape(-1, 3)-self.fixed_rhs
        warped = self.original.copy()
        warped[self.fixed] = self.positions
        if self.direct is not None:
            audit.checkpoint()
            solved = self.direct.solve(rhs)
            if solved is not None:
                warped[self.free] += solved/self.scale[:, None]
                return warped, {"solver": "verified_sparse_factorization"}
        statistics = []
        for coordinate in range(3):
            audit.checkpoint()
            b = rhs[:, coordinate]
            x0 = None
            prev_x = self._prev_x[coordinate]
            prev_bsq = self._prev_bsq[coordinate]
            if prev_x is not None and prev_bsq > 0.:
                alpha = float(np.dot(b, self._prev_b[coordinate]) / prev_bsq)
                if np.isfinite(alpha) and alpha != 0.:
                    x0 = alpha * prev_x
            result = lsqr(self.operator, b, atol=1e-9, btol=1e-9, iter_lim=3000, x0=x0)
            statistics.append({"coordinate": coordinate, "status": result[1], "iterations": result[2],
                               "residual_norm": result[3]})
            if result[1] not in (0, 1, 2):
                return None, statistics
            if np.isfinite(result[0]).all():
                bsq = float(np.dot(b, b))
                if bsq > 0. and np.isfinite(bsq):
                    self._prev_x[coordinate] = result[0]
                    self._prev_b[coordinate] = b.copy()
                    self._prev_bsq[coordinate] = bsq
            warped[self.free, coordinate] += result[0]/self.scale
        return warped, statistics


def _repair_constraints(base, indices, determinants, vertices, audit, movement_limit):
    selected = indices >= 0
    row, corner = np.where(selected)
    movable = indices[selected]
    columns = movable[:, None]*3+np.arange(3)
    previous_delta = edges = None

    def values(delta, jacobian=False):
        nonlocal previous_delta, edges
        audit.checkpoint()
        # SLSQP requests residuals and their derivatives at the same iterate.
        # Retain the same corner arithmetic and account for reused input buffers.
        if previous_delta is None or not np.array_equal(previous_delta, delta):
            points = base.copy()
            points[selected] += delta.reshape(-1, 3)[movable]*movement_limit
            edges = np.transpose(points[:, 1:]-points[:, 0, None], (0, 2, 1))
            previous_delta = delta.copy()
        e0 = edges[:, :, 0]
        e1 = edges[:, :, 1]
        e2 = edges[:, :, 2]
        c0x = e1[:, 1]*e2[:, 2] - e1[:, 2]*e2[:, 1]
        c0y = e1[:, 2]*e2[:, 0] - e1[:, 0]*e2[:, 2]
        c0z = e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]
        if not jacobian:
            det = e0[:, 0]*c0x + e0[:, 1]*c0y + e0[:, 2]*c0z
            return det/determinants-.051
        inv_det = 1.0/determinants
        c1x = e2[:, 1]*e0[:, 2] - e2[:, 2]*e0[:, 1]
        c1y = e2[:, 2]*e0[:, 0] - e2[:, 0]*e0[:, 2]
        c1z = e2[:, 0]*e0[:, 1] - e2[:, 1]*e0[:, 0]
        c2x = e0[:, 1]*e1[:, 2] - e0[:, 2]*e1[:, 1]
        c2y = e0[:, 2]*e1[:, 0] - e0[:, 0]*e1[:, 2]
        c2z = e0[:, 0]*e1[:, 1] - e0[:, 1]*e1[:, 0]
        gradient = np.empty((len(indices), 4, 3))
        gradient[:, 1, 0] = c0x * inv_det
        gradient[:, 1, 1] = c0y * inv_det
        gradient[:, 1, 2] = c0z * inv_det
        gradient[:, 2, 0] = c1x * inv_det
        gradient[:, 2, 1] = c1y * inv_det
        gradient[:, 2, 2] = c1z * inv_det
        gradient[:, 3, 0] = c2x * inv_det
        gradient[:, 3, 1] = c2y * inv_det
        gradient[:, 3, 2] = c2z * inv_det
        gradient[:, 0, :] = -(gradient[:, 1, :] + gradient[:, 2, :] + gradient[:, 3, :])
        jac = np.zeros((len(indices), vertices*3))
        jac[row[:, None], columns] = gradient[row, corner]*movement_limit
        return jac

    return values


def _repair_groups(indices, vertices):
    representative = indices.max(axis=1)
    row, corner = np.where(indices >= 0)
    graph = coo_matrix((np.ones(len(row), dtype=bool), (representative[row], indices[row, corner])),
                       shape=(vertices, vertices))
    count, groups = connected_components(graph, directed=False)
    return count, groups, groups[representative]


def _repair_displacement(base, indices, determinants, vertices, audit, movement_limit):
    full = _repair_constraints(base, indices, determinants, vertices, audit, movement_limit)
    initial = np.zeros(vertices*3)

    def solve(values, start):
        return minimize(lambda delta: .5*np.dot(delta, delta), start,
                        jac=lambda delta: delta, method="SLSQP", bounds=[(-1., 1.)]*len(start),
                        constraints=[{"type": "ineq", "fun": values, "jac": lambda x: values(x, True)}],
                        options={"maxiter": 150, "ftol": 1e-10})

    def solve_active(active, start):
        selected = indices[active]
        selected_base, selected_det = base[active], determinants[active]
        count, groups, cell_group = _repair_groups(selected, vertices)
        if count == 1:
            values = _repair_constraints(selected_base, selected, selected_det, vertices, audit, movement_limit)
            return solve(values, start), 1

        correction = np.zeros((vertices, 3))
        used_groups = np.unique(cell_group)
        iterations = 0
        for group in used_groups:
            incident = cell_group == group
            members = np.flatnonzero(groups == group)
            local = selected[incident]
            local = np.where(local >= 0, np.searchsorted(members, local), -1)
            values = _repair_constraints(selected_base[incident], local, selected_det[incident],
                                         len(members), audit, movement_limit)
            solution = solve(values, start.reshape(-1, 3)[members].ravel())
            if not solution.success or not np.isfinite(solution.x).all():
                return solution, len(used_groups)
            correction[members] = solution.x.reshape(-1, 3)
            iterations += solution.nit
        return OptimizeResult(x=correction.ravel(), success=True, status=0, nit=iterations), len(used_groups)

    result = None
    reduced_passes = 0
    active_components = 0
    retained = len(indices)
    if retained >= 64:
        active = full(initial) <= 0.
        start = initial
        for _ in range(3):
            count = int(np.count_nonzero(active))
            if not 0 < count < retained/2:
                break
            proposal, components = solve_active(active, start)
            reduced_passes += 1
            active_components = max(active_components, components)
            if not proposal.success or not np.isfinite(proposal.x).all():
                break
            start = np.clip(proposal.x, -1., 1.)
            residual = full(start)
            violated = residual < -1e-7
            if not np.isfinite(residual).all() or np.any(violated & active):
                break
            if not violated.any():
                retained = count
                result = proposal
                break
            active |= violated
    if result is None:
        result = solve(full, initial)
    delta = np.clip(result.x, -1., 1.)
    correction = delta.reshape(-1, 3)*movement_limit
    statistics = {"attempted": True, "status": int(result.status), "success": bool(result.success),
                  "iterations": int(result.nit), "affected_cells": len(indices), "vertices": vertices,
                  "maximum_correction_mm": float(np.linalg.norm(correction, axis=1).max()),
                  "coordinate_movement_limit_mm": movement_limit, "optimized_cell_constraints": retained,
                  "reduced_constraint_passes": reduced_passes, "maximum_active_components": active_components}
    residual = full(delta) if result.success and np.isfinite(result.x).all() else None
    if residual is None or not np.isfinite(residual).all() or np.any(residual < -1e-7):
        return None, statistics
    return correction, statistics


@timed('field.local_untangle')
def untangle_local(original, cells, determinants, candidate, fixed, audit, movement_limit,
                   max_bad_cells=32, max_vertices=96, max_affected=3000, *, ratios=None, minimum_z=None,
                   max_ratio=None, defer_large_solve=False):
    """Bounded least-displacement repair with exact incident-cell determinants.

    Fixed substrate vertices remain unchanged. The complete field is still
    independently checked for fold, substrate, layer order and inverse mapping.
    """
    if minimum_z is not None:
        low = candidate[:, 2] < minimum_z
        upper = np.nextafter(candidate[low, 2]+movement_limit, np.inf)
        if np.any(upper < minimum_z):
            return None, {"attempted": False, "reason": "below_bounded_repair"}
    if ratios is None:
        edges = np.transpose(candidate[cells[:, 1:]]-candidate[cells[:, 0, None]], (0, 2, 1))
        ratios = np.linalg.det(edges)/determinants
    bad = np.flatnonzero(ratios <= .05)
    if not len(bad) or len(bad) > max_bad_cells:
        return None, {"attempted": False, "bad_cells": len(bad)}
    vertices = np.setdiff1d(np.unique(cells[bad]), fixed)
    if not len(vertices) or len(vertices) > max_vertices:
        return None, {"attempted": False, "vertices": len(vertices)}
    lookup = np.full(len(original), -1, dtype=int)
    lookup[vertices] = np.arange(len(vertices))
    local = lookup[cells]
    affected = (local >= 0).any(axis=1)
    affected_count = int(np.count_nonzero(affected))
    if minimum_z is not None and np.any(lookup[low] < 0):
        return None, {"attempted": False, "reason": "below_at_unmoved_vertex"}
    if np.any(~affected[bad]) or affected_count > max_affected:
        return None, {"attempted": False, "vertices": len(vertices), "affected_cells": affected_count}
    if max_ratio is not None:
        unmoved_ratios = ratios[~affected]
        if np.any((~np.isfinite(unmoved_ratios)) | (unmoved_ratios > max_ratio)):
            return None, {"attempted": False, "reason": "overstretched_at_unmoved_cell",
                          "vertices": len(vertices), "affected_cells": affected_count,
                          "maximum_unmoved_ratio": float(np.max(unmoved_ratios))}
    # Exact box bounds on each edge vector e_j = p_j - p_0: every movable
    # corner moves by at most movement_limit per coordinate, so
    # |delta(e_{j,k})| <= (m_j + m_0) * movement_limit.
    bad_local = local[bad]
    bad_pts = candidate[cells[bad]]
    bad_edges = bad_pts[:, 1:] - bad_pts[:, 0, None]
    movable_mask = (bad_local >= 0).astype(float)
    span = (movable_mask[:, 1:] + movable_mask[:, 0, None])[:, :, None] * movement_limit
    abs_hi = np.abs(bad_edges) + span
    edge_bounds = np.sqrt(np.sum(abs_hi * abs_hi, axis=2))
    hadamard_max = edge_bounds[:, 0] * edge_bounds[:, 1] * edge_bounds[:, 2]
    bad_det = determinants[bad]
    target_ratio = 0.0509
    infeasible = hadamard_max < target_ratio * np.abs(bad_det)
    if not np.any(infeasible):
        lo = bad_edges - span
        hi = bad_edges + span

        def _imul(a_lo, a_hi, b_lo, b_hi):
            p1, p2, p3, p4 = a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi
            return np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)), np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))

        def _icross_comp(u_lo, u_hi, v_lo, v_hi):
            a_lo, a_hi = _imul(u_lo, u_hi, v_lo, v_hi)
            return a_lo, a_hi

        m0_lo, m0_hi = _icross_comp(lo[:, 1, 1], hi[:, 1, 1], lo[:, 2, 2], hi[:, 2, 2])
        m1_lo, m1_hi = _icross_comp(lo[:, 1, 2], hi[:, 1, 2], lo[:, 2, 1], hi[:, 2, 1])
        cx_lo, cx_hi = m0_lo - m1_hi, m0_hi - m1_lo
        m0_lo, m0_hi = _icross_comp(lo[:, 1, 2], hi[:, 1, 2], lo[:, 2, 0], hi[:, 2, 0])
        m1_lo, m1_hi = _icross_comp(lo[:, 1, 0], hi[:, 1, 0], lo[:, 2, 2], hi[:, 2, 2])
        cy_lo, cy_hi = m0_lo - m1_hi, m0_hi - m1_lo
        m0_lo, m0_hi = _icross_comp(lo[:, 1, 0], hi[:, 1, 0], lo[:, 2, 1], hi[:, 2, 1])
        m1_lo, m1_hi = _icross_comp(lo[:, 1, 1], hi[:, 1, 1], lo[:, 2, 0], hi[:, 2, 0])
        cz_lo, cz_hi = m0_lo - m1_hi, m0_hi - m1_lo
        dx_lo, dx_hi = _imul(lo[:, 0, 0], hi[:, 0, 0], cx_lo, cx_hi)
        dy_lo, dy_hi = _imul(lo[:, 0, 1], hi[:, 0, 1], cy_lo, cy_hi)
        dz_lo, dz_hi = _imul(lo[:, 0, 2], hi[:, 0, 2], cz_lo, cz_hi)
        det_lo = dx_lo + dy_lo + dz_lo
        det_hi = dx_hi + dy_hi + dz_hi
        pad = 1e-12 * np.maximum(1.0, np.maximum(np.abs(det_lo), np.abs(det_hi)))
        infeasible = np.where(bad_det > 0., det_hi + pad < target_ratio * bad_det,
                              det_lo - pad > target_ratio * bad_det)
    if not np.any(infeasible):
        # Exact multilinear extremum for 1, 2, or 3 movable vertices:
        # det(p0,p1,p2,p3) is affine in each vertex separately, so maximizing
        # sign(det_ref)*det over [-L, L]^(3m) attains its exact global maximum
        # at cube corners of (m-1) vertices with the last maximized by L*||g||_1.
        mov_counts = (bad_local >= 0).sum(axis=1)
        exact_idx = np.flatnonzero((mov_counts >= 1) & (mov_counts <= 3))
        if len(exact_idx):
            corners3 = np.array([[sx, sy, sz] for sx in (-1., 1.) for sy in (-1., 1.) for sz in (-1., 1.)])
            for bi in exact_idx:
                pts = bad_pts[bi]
                mov = np.flatnonzero(bad_local[bi] >= 0)
                dref = float(bad_det[bi])
                sign = 1. if dref > 0. else -1.
                need = target_ratio * abs(dref)
                last_k = int(mov[-1])

                def _eval_last(p_mat):
                    e1 = p_mat[:, 1] - p_mat[:, 0]
                    e2 = p_mat[:, 2] - p_mat[:, 0]
                    e3 = p_mat[:, 3] - p_mat[:, 0]
                    g1 = np.cross(e2, e3)
                    dval = np.einsum('ij,ij->i', e1, g1)
                    if last_k == 1:
                        g = g1
                    else:
                        g2 = np.cross(e3, e1)
                        if last_k == 2:
                            g = g2
                        else:
                            g3 = np.cross(e1, e2)
                            g = g3 if last_k == 3 else -(g1 + g2 + g3)
                    vals = sign * dval + movement_limit * np.sum(np.abs(g), axis=1)
                    scale_max = max(1., float(np.max(np.abs(dval))), float(movement_limit * np.max(np.sum(np.abs(g), axis=1))))
                    return float(np.max(vals)), scale_max

                if len(mov) == 1:
                    best_val, scale_max = _eval_last(pts[None])
                elif len(mov) == 2:
                    batch = np.repeat(pts[None], 8, axis=0)
                    batch[:, int(mov[0])] += movement_limit * corners3
                    best_val, scale_max = _eval_last(batch)
                else:
                    c1 = np.repeat(corners3, 8, axis=0)
                    c2 = np.tile(corners3, (8, 1))
                    batch = np.repeat(pts[None], 64, axis=0)
                    batch[:, int(mov[0])] += movement_limit * c1
                    batch[:, int(mov[1])] += movement_limit * c2
                    best_val, scale_max = _eval_last(batch)
                if best_val + 1e-12 * scale_max < need:
                    infeasible[bi] = True
                    break
    if np.any(infeasible):
        return None, {"attempted": False, "reason": "hadamard_infeasible_within_movement_limit",
                      "vertices": len(vertices), "affected_cells": affected_count,
                      "bad_cells": int(len(bad))}
    base = candidate[cells[affected]]
    indices = local[affected]
    determinants = determinants[affected]
    component_count, component, cell_component = _repair_groups(indices, len(vertices))
    correction = None
    attempted = False
    failed_group = None
    if component_count > 1:
        # Two moving vertices couple only if they occur in the same cell.
        # Unmoved vertices are constants and do not couple the constraints.
        # Solve the smallest disconnected components first so infeasible small
        # repairs fail immediately before larger solves run.
        independent = np.zeros((len(vertices), 3))
        statistics = {"attempted": True, "status": 0, "success": True, "iterations": 0,
                      "affected_cells": len(indices), "vertices": len(vertices),
                      "coordinate_movement_limit_mm": movement_limit,
                      "optimized_cell_constraints": 0, "reduced_constraint_passes": 0, "maximum_active_components": 0}
        group_data = []
        for group in range(component_count):
            members = np.flatnonzero(component == group)
            incident = cell_component == group
            group_data.append((3*len(members)*int(np.count_nonzero(incident)), group, members, incident))
        group_data.sort(key=lambda item: (item[0], item[1]))
        for work, group, members, incident in group_data:
            if defer_large_solve and work > _LARGE_REPAIR_MATRIX:
                break
            group_indices = indices[incident]
            group_indices = np.where(group_indices >= 0, np.searchsorted(members, group_indices), -1)
            attempted = True
            displacement, report = _repair_displacement(base[incident], group_indices, determinants[incident],
                                                        len(members), audit, movement_limit)
            if displacement is None:
                failed_group = (group, report)
                break
            independent[members] = displacement
            statistics["iterations"] += report["iterations"]
            statistics["optimized_cell_constraints"] += report["optimized_cell_constraints"]
            statistics["reduced_constraint_passes"] += report["reduced_constraint_passes"]
            statistics["maximum_active_components"] = max(statistics["maximum_active_components"],
                                                          report["maximum_active_components"])
        else:
            correction = independent
            statistics["maximum_correction_mm"] = float(np.linalg.norm(correction, axis=1).max())
    if correction is None:
        if failed_group is not None:
            group, report = failed_group
            report["independent_components"] = component_count
            report["failed_component"] = int(group)
            report["joint_fallback"] = False
            report["total_vertices"] = len(vertices)
            report["total_affected_cells"] = affected_count
            return None, report
        if defer_large_solve and 3*len(vertices)*affected_count > _LARGE_REPAIR_MATRIX:
            return None, {'attempted': attempted, 'reason': 'deferred_large_repair',
                          'vertices': len(vertices), 'affected_cells': affected_count,
                          'independent_components': component_count}
        correction, statistics = _repair_displacement(base, indices, determinants, len(vertices), audit, movement_limit)
        statistics["joint_fallback"] = False
    statistics["independent_components"] = component_count
    if correction is None:
        return None, statistics
    repaired = candidate.copy()
    repaired[vertices] += correction
    return repaired, statistics
