"""Allocation-bounded assembly of the existing rotation-field operators."""
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def support_predecessors(graph, seeds):
    # ADAPTED from main.ipynb cell 3, lines 20-118: retain one shortest-route
    # predecessor per cell. The zero-cost source inserts seeds in their
    # original order; the first predecessor retains NetworkX's path tie rule.
    if not seeds:
        raise ValueError('sources must not be empty')
    root = object()
    graph.add_weighted_edges_from((root, seed, 0.) for seed in seeds)
    try:
        options, distance = nx.dijkstra_predecessor_and_distance(graph, root)
    finally:
        graph.remove_node(root)
    del distance[root]
    predecessor = np.full(len(graph), -1, dtype=np.intp)
    for cell, rows in options.items():
        if cell is not root and rows[0] is not root:
            predecessor[cell] = rows[0]
    return distance, predecessor


def preferred_ancestors(predecessor, cell):
    """Use the same three-edge preferred ancestor and original fallbacks."""
    nearby = []
    parent = predecessor[cell]
    while parent >= 0 and len(nearby) < 3:
        nearby.append(parent)
        parent = predecessor[parent]
    yield from reversed(nearby)
    while parent >= 0:
        yield parent
        parent = predecessor[parent]


def graph_laplacian(pairs,count):
    # Same graph quadratic adapted in field.py from main.ipynb cell 4,
    # lines 111-216. Only assembly/storage changes here.
    pairs=np.asarray(pairs,dtype=np.int64).reshape(-1,2)
    rows=pairs[:,[0,0,1,1]].ravel();cols=pairs[:,[0,1,0,1]].ravel()
    values=np.tile([1,-1,-1,1],len(pairs))
    return coo_matrix((values,(rows,cols)),shape=(count,count)).tocsr()


def centered_cells(cells,vertex_count):
    # N=I-11^T/4, adapted from main.ipynb cell 7, lines 1-114,
    # calculate_deformation; same row/column/value order as field.py's loop.
    cells=np.asarray(cells)
    rows=np.repeat(np.arange(4*len(cells),dtype=np.int64),4)
    cols=np.repeat(cells,4,axis=0).ravel()
    values=np.tile((np.eye(4)-.25).ravel(),len(cells))
    return coo_matrix((values,(rows,cols)),shape=(4*len(cells),vertex_count)).tocsr()


class DirectLeastSquares:
    """Reusable sparse solve for a bounded, well-conditioned chart proposal."""

    def __init__(self, operator):
        self.transpose = operator.T
        self.factor = None
        self.status = "outside_size_range"
        count = operator.shape[1]
        if not 1024 <= count <= 20000:
            return
        try:
            self.normal = (self.transpose @ operator).tocsc()
            if self.normal.nnz > 24*count:
                self.status = "dense_normal_matrix"
                return
            factor = splu(self.normal, permc_spec="MMD_AT_PLUS_A")
        except (RuntimeError, ValueError, MemoryError):
            self.status = "factorization_failed"
            return
        pivots = np.abs(factor.U.diagonal())
        if np.isfinite(pivots).all() and pivots.min() > 1e-9*pivots.max():
            self.factor = factor
            self.status = "ready"
        else:
            self.status = "unresolved_pivots"

    def solve(self, rhs):
        if self.factor is None:
            return None
        target = self.transpose @ rhs
        result = self.factor.solve(target)
        error = np.max(np.abs(self.normal @ result-target), axis=0)
        bound = 1e-10*np.maximum(1., np.max(np.abs(target), axis=0))
        if np.isfinite(result).all() and np.all(error <= bound):
            return result
        return None
