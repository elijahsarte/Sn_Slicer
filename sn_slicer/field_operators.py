"""Allocation-bounded assembly of the existing rotation-field operators."""
import numpy as np
from scipy.sparse import coo_matrix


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
