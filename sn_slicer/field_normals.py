"""Continuous vertex normals constrained to advance every incident layer chart."""
import numpy as np
from scipy.optimize import linprog, minimize
from .math3d import unit


def coherent_vertex_normals(vertices,cells,normals,weights):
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
    repaired=0;unresolved=[]
    for vertex in failing:
        adjacent=normals[np.any(cells==vertex,axis=1)]
        # Find whether the incident normals share a strict hemisphere. The
        # margin makes normalization safe and rejects an empty forward cone.
        result=linprog([0.,0.,0.,-1.],A_ub=np.column_stack((-adjacent,np.ones(len(adjacent)))),
                       b_ub=np.zeros(len(adjacent)),bounds=[(-1,1)]*3+[(0,1)],method='highs')
        if not result.success or result.x[3]<=1e-6:
            unresolved.append(int(vertex));continue
        margin=min(.05,result.x[3]*.5)
        goal=averaged[vertex].copy()
        close=minimize(lambda v:.5*np.sum((v-goal)**2),result.x[:3],jac=lambda v:v-goal,
                       constraints={'type':'ineq','fun':lambda v:adjacent@v-margin,'jac':lambda v:adjacent},
                       bounds=[(-1,1)]*3,method='SLSQP',options={'ftol':1e-10,'maxiter':100})
        value=close.x if close.success and np.all(adjacent@close.x>=margin-1e-8) else result.x[:3]
        value/=np.linalg.norm(value)
        if np.min(adjacent@value)<=1e-6:
            unresolved.append(int(vertex));continue
        averaged[vertex]=value;repaired+=1
    from .normal_conditioning import condition_forward_normals
    averaged,conditioned=condition_forward_normals(vertices,cells,normals,averaged)
    dots=np.einsum('ij,ikj->ik',normals,averaged[cells])
    unresolved=np.unique(cells[dots<=1e-6]).tolist()
    return averaged,{'constrained_vertices':repaired,'conditioning_improvements':conditioned,
                     'unresolved_vertices':unresolved,'minimum_forward_normal_cosine':float(dots.min())}
