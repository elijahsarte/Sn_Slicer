import numpy as np
from scipy.sparse import coo_matrix
from sn_slicer.field_operators import graph_laplacian,centered_cells


def same(a,b):
    for name in ('indptr','indices','data'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))


def test_laplacian_matches_prior_assembly_including_duplicates_and_empty():
    for pairs in ([],[(0,1),(1,2),(0,1),(2,2)]):
        rows=[];cols=[];values=[]
        for i,j in pairs:
            rows.extend((i,i,j,j));cols.extend((i,j,i,j));values.extend((1,-1,-1,1))
        same(graph_laplacian(pairs,4),coo_matrix((values,(rows,cols)),shape=(4,4)).tocsr())


def test_centered_operator_matches_prior_assembly_and_products():
    rng=np.random.default_rng(71);cells=rng.integers(0,40,(200,4));rows=[];cols=[];values=[]
    for i,cell in enumerate(cells):
        for j in range(4):
            for k in range(4):
                rows.append(4*i+j);cols.append(int(cell[k]));values.append((1 if j==k else 0)-.25)
    old=coo_matrix((values,(rows,cols)),shape=(800,40)).tocsr();new=centered_cells(cells,40)
    same(new,old);points=rng.normal(size=(40,3));np.testing.assert_array_equal(new@points,old@points)
def test_direct_factor_matches_iterative_solution_and_declines_rank_deficiency():
    import numpy as np
    from scipy.sparse import diags, eye, vstack
    from scipy.sparse.linalg import lsqr
    from sn_slicer.field_operators import DirectLeastSquares

    count = 1024
    differences = diags([-np.ones(count), np.ones(count-1)], [0, 1], format="csr")
    operator = vstack([eye(count, format="csr"), differences], format="csr")
    rng = np.random.default_rng(324)
    rhs = rng.uniform(-1., 1., (2*count, 3))
    direct = DirectLeastSquares(operator).solve(rhs)
    reference = np.column_stack([lsqr(operator, axis, atol=1e-12, btol=1e-12)[0] for axis in rhs.T])
    np.testing.assert_allclose(direct, reference, atol=1e-10)

    deficient = diags(np.r_[np.ones(count-1), 0.], format="csr")
    assert DirectLeastSquares(deficient).solve(rhs[:count]) is None
def test_support_predecessors_keep_ties_and_the_original_ancestor_order():
    import networkx as nx
    from sn_slicer.field_operators import preferred_ancestors, support_predecessors

    graph = nx.Graph()
    graph.add_nodes_from(range(8))
    graph.add_weighted_edges_from([(0, 2, 1.), (1, 2, 1.), (2, 3, 0.), (3, 4, 2.),
                                  (4, 5, 1.), (5, 6, 1.), (6, 7, 1.)])
    seeds = {0, 1}
    distance, paths = nx.multi_source_dijkstra(graph, seeds)
    updated, predecessor = support_predecessors(graph, seeds)
    assert distance == updated
    assert set(graph.nodes) == set(range(8))
    for cell, path in paths.items():
        start = max(0, len(path)-4)
        assert list(preferred_ancestors(predecessor, cell)) == path[start:-1]+path[:start][::-1]
