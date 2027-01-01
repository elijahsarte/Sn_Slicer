"""Condition interpolation of build-coordinate normals on a shared hemisphere.

Original mathematics, not notebook extraction. This changes a geometric proposal,
never the permitted nozzle domain or any physical acceptance criterion.
"""
import numpy as np
from scipy.optimize import minimize
from .math3d import unit


def incident_cell_index(cells, vertex_count):
    """Stable vertex-to-cell incidence; original cell order within each vertex."""
    flat = cells.ravel()
    order = np.argsort(flat, kind='stable') // cells.shape[1]
    offsets = np.r_[0, np.cumsum(np.bincount(flat, minlength=vertex_count))]
    return order, offsets


def _best_forward_cosine(adjacent, value, old):
    linear=np.column_stack((adjacent,-np.ones(len(adjacent))))
    # Maximize the minimum incident-cell forward cosine in the unit ball:
    # max t, n_c.v >= t for every incident cell, v.v <= 1.
    # A cosine below .5 only triggers improvement; it never rejects a chart.
    result=minimize(lambda x:-x[3],np.r_[value,old],jac=lambda x:np.array([0.,0.,0.,-1.]),
        constraints=[{'type':'ineq','fun':lambda x:adjacent@x[:3]-x[3],'jac':lambda x:linear},
                     {'type':'ineq','fun':lambda x:1-x[:3]@x[:3],'jac':lambda x:np.r_[-2*x[:3],0.]}],
        bounds=[(-1.,1.)]*4,method='SLSQP',options={'ftol':1e-11,'maxiter':100})
    if result.success and np.linalg.norm(result.x[:3])>1e-12:
        candidate=unit(result.x[:3]);new=float(np.min(adjacent@candidate))
        if new>max(old,1e-6)+1e-9:
            return candidate
    return None


def condition_forward_normals(vertices,cells,normals,averaged,incidence=None,quality=None):
    dots=np.einsum('ij,ikj->ik',normals,averaged[cells])
    selected=np.unique(cells[dots<.5]);improved=0
    if not len(selected):return averaged,improved
    order,offsets=incident_cell_index(cells,len(vertices)) if incidence is None else incidence
    for vertex in selected:
        ids=np.unique(order[offsets[vertex]:offsets[vertex+1]])
        adjacent=np.unique(normals[ids],axis=0)
        value=averaged[vertex];old=float(np.min(adjacent@value))
        if quality is not None:
            incident=quality[ids]
            maximum=float(incident.max())
            reliable=ids[incident>=max(.01,.25*maximum)] if maximum>0 else ids
            if 0<len(reliable)<len(ids) and float(np.min(adjacent@value))>1e-6:
                subset=np.unique(normals[reliable],axis=0)
                old_subset=float(np.min(subset@value))
                candidate=_best_forward_cosine(subset,value,old_subset)
                # Prefer well-shaped incident cells, but never rotate a shared
                # normal out of the forward hemisphere of any incident cell.
                if (candidate is not None
                        and float(np.min(adjacent@candidate))>1e-6):
                    averaged[vertex]=candidate;improved+=1
                continue
        candidate=_best_forward_cosine(adjacent,value,old)
        if candidate is not None:
            averaged[vertex]=candidate;improved+=1
    return averaged,improved
