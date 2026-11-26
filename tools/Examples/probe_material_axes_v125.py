"""Test conservative extra separating directions on a recorded failed path."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from probe_recorded_deposition_v119 import replay


def check_axes(component, matrix, bounds, middle, margin, material, ids, projection):
    centers, axes, half = material.geometry_arrays(ids)
    rotation = matrix[:3, :3]
    delta = centers-middle
    distance = np.linalg.norm(delta, axis=1)
    delta /= np.maximum(distance[:, None], 1e-20)
    old = np.concatenate((axes.transpose(0, 2, 1), np.broadcast_to(rotation.T, axes.shape), delta[:, None]), axis=1)
    cross = np.cross(axes.transpose(0, 2, 1)[:, :, None, :], rotation.T[None, None, :, :]).reshape(-1, 9, 3)
    axis = rotation[:, 2]
    radial = delta-(delta@axis)[:, None]*axis
    geometry = component.geometry
    slope = geometry.radius/geometry.height if geometry.kind == 'cone' else 0.
    cones = np.stack((radial, radial-slope*axis, radial+slope*axis), axis=1)
    directions = np.concatenate((old, cross, cones), axis=1)
    lengths = np.linalg.norm(directions, axis=2)
    eligible = lengths > 1e-9
    directions /= np.maximum(lengths[..., None], 1e-20)
    lo, hi = projection(component, matrix, bounds, middle, directions)
    local = np.einsum('bki,bij->bkj', directions, axes)
    extent = (half[:, 0, None]*abs(local[:, :, 0])+half[:, 1, None]*np.linalg.norm(local[:, :, :2], axis=2)
              +half[:, 2, None]*abs(local[:, :, 2]))
    centers = np.einsum('bki,bi->bk', directions, centers)
    gaps = np.maximum(lo-(centers+extent), (centers-extent)-hi)
    return bool(np.all(np.any(eligible & (gaps > margin), axis=1)))


def run(args):
    sys.path.insert(0, str(args.engine.resolve()))
    from sn_slicer import material_collision

    counts = Counter()
    check = material_collision._batch_separated

    def expanded(component, matrix, bounds, middle, margin, material, ids):
        if check(component, matrix, bounds, middle, margin, material, ids):
            return True
        counts[component.geometry.kind+'.probes'] += 1
        result = check_axes(component, matrix, bounds, middle, margin, material, ids,
                            material_collision._component_projection)
        counts[component.geometry.kind+'.certificates'] += result
        return result

    material_collision._batch_separated = expanded
    try:
        return replay(args.engine, args.journal, args.output, args.boundary, args.contour, args.archive)
    finally:
        material_collision._batch_separated = check
        (args.output/'extended-material-axes.json').write_text(json.dumps(counts, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('engine', 'journal', 'output', 'archive'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--boundary', type=int, required=True)
    parser.add_argument('--contour', type=int, required=True)
    raise SystemExit(run(parser.parse_args()))
