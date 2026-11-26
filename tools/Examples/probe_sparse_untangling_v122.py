"""Test sparse linear feasibility steps against a captured field-repair workload."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack


def proposal(base, indices, old, lower, movement, maximum_steps):
    moving = indices >= 0
    rows, corners = np.where(moving)
    vertices = indices[moving]
    columns = (vertices[:, None]*3+np.arange(3)).ravel()
    target = .051001
    variables = lower.size
    shape = lower.shape
    delta = np.maximum(lower, 0.)
    radius = .15
    report = []

    def state(value):
        points = base.copy()
        points[moving] += value.reshape(shape)[vertices]*movement
        edges = points[:, 1:]-points[:, 0, None]
        ratios = np.linalg.det(edges.transpose(0, 2, 1))/old
        return edges, ratios

    unit = eye(variables, format='csr')
    empty = csr_matrix((variables, 1))
    displacement_cost = np.r_[np.zeros(variables), np.full(variables, .02/variables), 1.]
    auxiliaries = vstack((hstack((unit, -unit, empty)), hstack((-unit, -unit, empty))), format='csr')

    edges, ratios = state(delta)
    for i in range(maximum_steps):
        if ratios.min() >= .051:
            return delta, report
        x, y, z = edges.transpose(1, 0, 2)
        tail = np.stack((np.cross(y, z), np.cross(z, x), np.cross(x, y)), axis=1)*(movement/old)[:, None, None]
        jac = np.concatenate((-tail.sum(axis=1, keepdims=True), tail), axis=1)
        entries = jac[rows, corners]
        row_scale = np.sqrt(np.bincount(rows, np.einsum('ij,ij->i', entries, entries), minlength=len(base)))
        row_scale = np.maximum(row_scale, 1e-12)
        matrix = coo_matrix(((entries/row_scale[rows, None]).ravel(), (np.repeat(rows, 3), columns)),
                            shape=(len(base), variables)).tocsr()
        residual = (ratios-target)/row_scale
        slack = csr_matrix(-np.ones((len(base), 1)))
        zeros = csr_matrix((len(base), variables))
        constraint = vstack((hstack((-matrix, zeros, slack)), auxiliaries), format='csr')
        limits = np.r_[residual, np.zeros(2*variables)]
        low = np.maximum(lower-delta, -radius).ravel()
        high = np.minimum(1.-delta, radius).ravel()
        bounds = [*zip(low, high), *((0., None),)*(variables+1)]
        result = linprog(displacement_cost, A_ub=constraint, b_ub=limits, bounds=bounds,
                         method='highs', options={'time_limit': 3., 'dual_feasibility_tolerance': 1e-8,
                                                  'primal_feasibility_tolerance': 1e-8})
        item = {'iteration': i, 'status': int(result.status), 'min_volume_ratio': float(ratios.min()),
                'below_target': int(np.count_nonzero(ratios < target)), 'radius': radius}
        if not result.success:
            report.append(item)
            return None, report
        step = result.x[:variables].reshape(shape)
        baseline = float(np.linalg.norm(np.minimum(0., residual)))
        item.update(slack=float(result.x[-1]), violation=baseline)
        improvements = []
        for fraction in (1., .5, .25, .125):
            candidate = np.clip(delta+step*fraction, lower, 1.)
            new_edges, new_ratios = state(candidate)
            score = float(np.linalg.norm(np.minimum(0., (new_ratios-target)/row_scale)))
            improvements.append((score, candidate, new_edges, new_ratios, fraction))
        score, found, next_edges, next_ratios, fraction = min(improvements, key=lambda item: item[0])
        item['next_violation'], item['step_fraction'] = score, fraction
        report.append(item)
        if score < baseline:
            delta, edges, ratios = found, next_edges, next_ratios
            radius = min(.6, radius*1.4) if fraction == 1 else max(.005, radius*.6)
        else:
            radius *= .4
            if radius < .001:
                break
    return (delta if ratios.min() >= .051 else None), report


def run(archive, case, output, steps):
    with np.load(archive) as inputs:
        candidate, cells, determinants = (inputs[k] for k in (case, 'cells', 'determinants'))
        fixed, movement, minimum = (inputs[k] for k in ('fixed', 'movement_limit', 'minimum_z'))
    edges = (candidate[cells[:, 1:]]-candidate[cells[:, 0, None]]).transpose(0, 2, 1)
    ratios = np.linalg.det(edges)/determinants
    missing = cells[ratios <= .05]
    movable = np.setdiff1d(np.unique(missing), fixed)
    lookup = np.full(len(candidate), -1)
    lookup[movable] = np.arange(len(movable))
    indices = lookup[cells]
    incident = (indices >= 0).any(axis=1)
    lower = np.full((len(movable), 3), -1.)
    lower[:, 2] = np.maximum(-1., (minimum-candidate[movable, 2])/movement)
    start = perf_counter()
    correction, report = proposal(candidate[cells[incident]], indices[incident], determinants[incident],
                                  lower, movement, steps)
    outcome = {'case': case, 'seconds': perf_counter()-start, 'iterations': report,
               'moving_vertices': len(movable), 'incident_cells': int(incident.sum()), 'result': None}
    if correction is not None:
        final = candidate.copy()
        final[movable] += correction*movement
        edges = (final[cells[:, 1:]]-final[cells[:, 0, None]]).transpose(0, 2, 1)
        ratio = np.linalg.det(edges)/determinants
        outcome['result'] = {'min_volume_ratio': float(ratio.min()), 'min_z': float(final[:, 2].min()),
                             'max_movement': float(np.max(abs(correction*movement)))}
    output.write_text(json.dumps(outcome, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('case')
    cli.add_argument('output', type=Path)
    cli.add_argument('--steps', type=int, default=24)
    args = cli.parse_args()
    run(args.archive, args.case, args.output, args.steps)
