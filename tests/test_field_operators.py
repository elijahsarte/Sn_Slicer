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
