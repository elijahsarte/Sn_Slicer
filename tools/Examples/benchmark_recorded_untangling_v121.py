"""Time a local repair on one captured production geodesic candidate."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('case')
    parser.add_argument('output', type=Path)
    parser.add_argument('--seconds', type=float, default=60.)
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.deformation import untangle_local

    class BudgetExpired(Exception):
        pass

    class Audit:
        def checkpoint(self):
            if perf_counter()-start > args.seconds:
                raise BudgetExpired

    with np.load(args.archive) as saved:
        original, cells, fixed = (saved[key] for key in ('original', 'cells', 'fixed'))
        candidate = saved[args.case]
        determinants = saved['determinants']
        movement_limit, minimum_z = (saved[key].item() for key in ('movement_limit', 'minimum_z'))
    start = perf_counter()
    result = None
    try:
        result, statistics = untangle_local(original, cells, determinants, candidate, fixed, Audit(),
            movement_limit, max_bad_cells=128, max_vertices=256, max_affected=12000, minimum_z=minimum_z)
        status = 'repaired' if result is not None else 'declined'
    except BudgetExpired:
        statistics = {}
        status = 'cancelled_at_checkpoint'
    elapsed = perf_counter()-start
    witness = None
    if result is not None:
        edges = np.transpose(result[cells[:, 1:]]-result[cells[:, 0, None]], (0, 2, 1))
        witness = {
            'minimum_volume_ratio': float(np.min(np.linalg.det(edges)/determinants)),
            'minimum_z': float(result[:, 2].min()),
            'required_minimum_z': minimum_z,
            'max_coordinate_displacement_mm': float(np.max(abs(result-candidate))),
            'fixed_vertices_equal': bool(np.array_equal(result[fixed], candidate[fixed])),
            'result_sha256': hashlib.sha256(result.tobytes()).hexdigest(),
        }
    report = {'revision': ALGORITHM_REVISION, 'case': args.case, 'status': status,
              'seconds': elapsed, 'statistics': statistics, 'witness': witness}
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
