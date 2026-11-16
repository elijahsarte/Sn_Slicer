"""Radial rotation-field objective adapted from the supplied main.ipynb."""
import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .notebook_math import plane_fit
from .audit import PlanningError


def support_routes(vertices, cells, centers, seeds):
    # ADAPTED from main.ipynb cell 2, lines 52-71 and cell 3, lines 30-41:
    # the original uses POINT neighbours for paths, not face neighbours.
    # A sparse incidence product replaces VTK/Python graph construction and
    # multi-source Dijkstra avoids materializing a Python path for every cell.
    count = len(cells)
    incidence = coo_matrix((np.ones(cells.size, dtype=bool),
                            (cells.ravel(), np.repeat(np.arange(count), 4))),
                           shape=(len(vertices), count)).tocsr()
    graph = (incidence.T @ incidence).tocsr()
    graph.setdiag(False); graph.eliminate_zeros()
    rows = np.repeat(np.arange(count), np.diff(graph.indptr))
    graph = graph.astype(float)
    graph.data = np.linalg.norm(centers[rows]-centers[graph.indices], axis=1)
    distances, predecessors, roots = dijkstra(graph, directed=False, indices=seeds,
                                              min_only=True, return_predecessors=True)
    if not np.isfinite(distances).all():
        raise PlanningError("DISCONNECTED_FIELD", "Some cells cannot reach the supporting surface")
    highest = centers[:, 2].copy()
    for cell in np.argsort(distances, kind="stable"):
        parent = predecessors[cell]
        if parent >= 0:
            highest[cell] = max(highest[cell], highest[parent])
    return graph, distances, roots, highest


def rotation_vectors(vertices, cells, centers, pairs, paths, distances, seeds, settings, audit):
    point_graph, distances, roots, highest = support_routes(vertices, cells, centers, seeds)
    # ADAPTED from main.ipynb cell 2, lines 73-143. Only actual exposed
    # tetrahedral faces define surface constraints. Interior cells have none.
    faces = {}
    neighbors = [set() for _ in cells]
    edges = {}
    for i, cell in enumerate(cells):
        for f in itertools.combinations(cell, 3):
            key = tuple(sorted(f))
            faces[key] = None if key in faces else i
        for edge in itertools.combinations(cell, 2):
            key = tuple(sorted(edge))
            adjacent = edges.setdefault(key, [])
            for j in adjacent:
                neighbors[i].add(j)
                neighbors[j].add(i)
            adjacent.append(i)
    normals = np.full((len(cells), 3), np.nan)
    for face, cell in faces.items():
        if cell is None:
            continue
        points = vertices[list(face)]
        n = np.cross(points[1]-points[0], points[2]-points[0])
        magnitude = np.linalg.norm(n)
        if magnitude <= 1e-14:
            continue
        n /= magnitude
        if np.dot(n, points.mean(axis=0)-centers[cell]) < 0:
            n = -n
        if not np.isfinite(normals[cell, 2]) or n[2] < normals[cell, 2]:
            normals[cell] = n
    phi = np.arccos(np.clip(normals[:, 2], -1, 1))
    overhang = phi > np.deg2rad(90+settings.max_overhang)
    overhang[seeds] = False
    in_air = highest > centers[:, 2]+settings.layer_height
    radial = centers[:, :2].copy()
    length = np.linalg.norm(radial, axis=1)
    radial /= np.maximum(length[:, None], 1e-12)
    # ADAPTED from main.ipynb cell 3, lines 30-116. Fit the gradient of
    # distance to the bed in each boundary neighbourhood. Resolve axis-center
    # and rank-deficient neighbourhoods explicitly instead of dividing by zero.
    gradient = np.zeros(len(cells))
    for i in np.flatnonzero(overhang):
        local = [j for j in neighbors[i] | {int(i)} if overhang[j]]
        if len(local) >= 3:
            points = np.column_stack((centers[local, :2], [distances[j] for j in local]))
            _, normal = plane_fit(points.T)
            if normal[2] < 0:
                normal = -normal
            gradient[i] = np.dot(radial[i], normal[:2])
        else:
            toward_base = centers[roots[i], :2]-centers[i, :2]
            gradient[i] = np.sign(np.dot(radial[i], toward_base))
    # main.ipynb cell 3, lines 96-111, two-ring nonzero smoothing. Perform
    # every requested iteration (the original updates outside its loop).
    active = np.flatnonzero(gradient != 0)
    neighbourhoods = []
    for i in active:
        # ADAPTED from main.ipynb cell 3, lines 96-111: its smoothing uses
        # POINT-neighbour rings; the plane fit above uses EDGE neighbours.
        first = point_graph.indices[point_graph.indptr[i]:point_graph.indptr[i+1]]
        local = set(first)
        for j in first:
            local.update(point_graph.indices[point_graph.indptr[j]:point_graph.indptr[j+1]])
        neighbourhoods.append(np.array([j for j in local if gradient[j] != 0], dtype=int))
    for _ in range(settings.field_initial_smoothing):
        audit.checkpoint()
        smoothed = gradient.copy()
        for i, local in zip(active, neighbourhoods):
            if len(local):
                smoothed[i] = gradient[local].mean()
        gradient = smoothed
    # ADAPTED from main.ipynb cell 4, lines 8-27. The overhang deficit and
    # steep-overhang compensation determine magnitude, not tangent yaw.
    magnitude = np.abs(np.deg2rad(90+settings.max_overhang)-phi)
    magnitude[in_air] += 2*(np.pi-phi[in_air])
    targets = np.clip(magnitude*gradient*settings.field_multiplier,
                      -np.deg2rad(settings.field_angle), np.deg2rad(settings.field_angle))
    selected = np.flatnonzero(overhang & np.isfinite(targets) & (gradient != 0))
    if not len(selected):
        return np.zeros((len(cells), 3))
    # ADAPTED from main.ipynb cell 4, lines 132-216. Preserve the original
    # squared residuals supplied to least_squares, hence its quartic objective.
    # Sparse COO assembly avoids repeated Python assignments into a LIL matrix.
    left, right = np.asarray(pairs).T
    rows = np.r_[np.arange(len(pairs)), np.arange(len(pairs)), len(pairs)+np.arange(len(selected))]
    columns = np.r_[left, right, selected]
    weight = settings.field_smoothing

    def residual(values):
        audit.checkpoint()
        return np.r_[weight*(values[left]-values[right])**2, (values[selected]-targets[selected])**2]

    def jacobian(values):
        difference = 2*weight*(values[left]-values[right])
        return coo_matrix((np.r_[difference, -difference, 2*(values[selected]-targets[selected])], (rows, columns)),
                          shape=(len(pairs)+len(selected), len(cells))).tocsr()

    solved = least_squares(residual, np.zeros(len(cells)), jac=jacobian, max_nfev=100, ftol=1e-6)
    # ADAPTED from main.ipynb cell 4, lines 35-51, calculate_rotation_matrices.
    tangent = np.column_stack((-radial[:, 1], radial[:, 0], np.zeros(len(cells))))
    tangent[length < 1e-12] = [1., 0., 0.]
    audit.emit('notebook_field', 'Optimized the notebook radial field and steep-overhang constraints',
               data={"source": "main.ipynb cells 2, 3, 4", "surface_constraints": len(selected),
                     "in_air_cells": int(in_air.sum()), "iterations": solved.nfev, "solver_status": solved.status,
                     "support_graph": "point neighbours", "plane_fit_graph": "edge neighbours",
                     "smoothing_graph": "two point-neighbour rings"},
               math={"objective": "sum_edges(lambda*(r_i-r_j)^2)^2 + sum_boundary((r_i-target_i)^2)^2",
                     "targets": targets, "rotation_radians": solved.x, "in_air": in_air})
    return tangent*solved.x[:, None]


def refine_deformation(a, free, cells, rhs, initial, audit):
    # ADAPTED from main.ipynb cell 7, lines 42-57 and 59-88. Preserve the
    # per-cell squared Frobenius residual (least_squares squares it again).
    # Exact attachment constraints and the final no-fold test are additions.
    operator = a[:, free]
    indices = np.full(a.shape[1], -1, dtype=int)
    indices[free] = np.arange(len(free))
    vertices = indices[cells]
    columns = (vertices[:, :, None]*3+np.arange(3)).ravel()
    rows = np.repeat(np.arange(len(cells)), 12)
    retained = np.repeat(vertices.ravel() >= 0, 3)

    def residual(values):
        audit.checkpoint()
        error = (operator @ values.reshape(-1, 3)-rhs).reshape(-1, 4, 3)
        return np.sum(error**2, axis=(1, 2))

    def jacobian(values):
        error = (operator @ values.reshape(-1, 3)-rhs).reshape(-1, 4, 3)
        error -= error.mean(axis=1, keepdims=True)
        return coo_matrix((2*error.ravel()[retained], (rows[retained], columns[retained])),
                          shape=(len(cells), len(free)*3)).tocsr()

    result = least_squares(residual, initial.ravel(), jac=jacobian, max_nfev=40, ftol=1e-6)
    audit.emit('notebook_deformation', 'Refined cell compatibility with the original notebook objective',
               data={"source": "main.ipynb cell 7, lines 42-88", "evaluations": result.nfev, "solver_status": result.status,
                     "maximum_cell_residual": float(np.max(result.fun))},
               math={"objective": "sum_cells(||N*Q_c - R_c*N*P_c||_F^2)^2"})
    return result.x.reshape(-1, 3)
