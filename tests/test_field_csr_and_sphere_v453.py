import itertools
import networkx as nx
import numpy as np
from scipy.spatial import Delaunay
import trimesh

from sn_slicer.field_operators import (
    support_predecessors,
    support_predecessors_csr,
    tet_face_adjacency,
)
from sn_slicer.proximity import SurfaceIndex


def test_tet_face_adjacency_and_csr_dijkstra_match_networkx():
    rng = np.random.default_rng(453)
    pts = rng.uniform(-5.0, 5.0, (120, 3))
    cells = Delaunay(pts).simplices
    centers = pts[cells].mean(axis=1)
    seeds = np.flatnonzero(centers[:, 2] < -3.0)

    graph = nx.Graph()
    graph.add_nodes_from(range(len(cells)))
    seen = {}
    ref_edges = set()
    for i, cell in enumerate(cells):
        for face in itertools.combinations(cell, 3):
            key = tuple(sorted(face))
            if key in seen:
                j = seen[key]
                graph.add_edge(i, j, weight=float(np.linalg.norm(centers[i] - centers[j])))
                ref_edges.add((min(i, j), max(i, j)))
            else:
                seen[key] = i

    ii, jj, weights = tet_face_adjacency(cells, centers)
    got_edges = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(ii, jj)}
    assert got_edges == ref_edges

    ref_dist, _ = support_predecessors(graph, set(seeds.tolist()))
    dist, pred = support_predecessors_csr(ii, jj, weights, len(cells), seeds)
    ref_arr = np.array([ref_dist[i] for i in range(len(cells))])
    np.testing.assert_allclose(dist, ref_arr, rtol=0.0, atol=1e-12)
    assert np.all(pred[seeds] == -1)
    non_seeds = np.setdiff1d(np.arange(len(cells)), seeds)
    assert np.all((pred[non_seeds] >= 0) & (pred[non_seeds] < len(cells)))


def test_surface_index_sphere_filter_matches_closest_distance():
    mesh = trimesh.creation.icosphere(subdivisions=4)
    rng = np.random.default_rng(4530)
    pts = rng.uniform(-1.2, 1.2, (500, 3))
    index = SurfaceIndex(mesh)
    c0, d0, tid0 = index.closest_point(pts, filter_sphere=False)
    c1, d1, _ = index.closest_point(pts, filter_sphere=True)
    np.testing.assert_allclose(d1, d0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(c1, c0, rtol=0.0, atol=1e-14)
    expected = trimesh.proximity.closest_point(mesh, pts)
    np.testing.assert_array_equal(c0, expected[0])
    np.testing.assert_array_equal(d0, expected[1])
    np.testing.assert_array_equal(tid0, expected[2])
