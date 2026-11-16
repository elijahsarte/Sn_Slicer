"""Numerical functions extracted/adapted from the user's original main.ipynb.

Cell indices below are ZERO-BASED notebook cell indices; line numbers are
ONE-BASED source lines inside the cell (not JSON lines). main.ipynb is unmodified.
See docs/NOTEBOOK_PROVENANCE.md for changes and the original file hash.
"""

import numpy as np


def plane_fit(points):
    # EXTRACTED/ADAPTED from main.ipynb, cell 3, lines 1-18, planeFit.
    # Changes: snake_case; explicit ValueError instead of assert; finite checks.
    points = np.asarray(points, dtype=float)
    points = np.reshape(points, (points.shape[0], -1))
    if points.shape[0] > points.shape[1] or not np.isfinite(points).all():
        raise ValueError("Insufficient or nonfinite points for plane fitting")
    center = points.mean(axis=1)
    centered = points-center[:, None]
    return center, np.linalg.svd(centered @ centered.T)[0][:, -1]


def tetrahedron_volume(p1, p2, p3, p4):
    # EXTRACTED from main.ipynb, cell 15, lines 1-7, tetrahedron_volume.
    matrix = np.vstack([p2-p1, p3-p1, p4-p1])
    return np.abs(np.linalg.det(matrix))/6


def barycentric_coordinates(vertices, point):
    # ADAPTED from main.ipynb, cell 15, lines 9-33,
    # calc_barycentric_coordinates. The original uses unsigned sub-volumes.
    # Signed affine coordinates here detect exterior points instead of hiding
    # negative weights, while retaining the notebook's barycentric mapping.
    vertices = np.asarray(vertices, dtype=float)
    matrix = (vertices[1:]-vertices[0]).T
    if abs(np.linalg.det(matrix)) < 1e-13:
        raise ValueError("The points do not form a valid tetrahedron (zero volume)")
    tail = np.linalg.solve(matrix, np.asarray(point)-vertices[0])
    return np.r_[1-tail.sum(), tail]


def project_point_onto_plane(plane_x_axis, plane_y_axis, point):
    # EXTRACTED from main.ipynb, cell 15, lines 35-39,
    # project_point_onto_plane (formatting only).
    projected_x = np.sum(plane_x_axis*point, axis=1)
    projected_y = np.sum(plane_y_axis*point, axis=1)
    return np.array([projected_x, projected_y]).T
