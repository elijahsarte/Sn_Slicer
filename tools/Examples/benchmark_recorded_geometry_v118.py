"""Matched native partition, section and determinant checks from saved meshes."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np


def measure(task, repeats):
    expected = task()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        actual = task()
        timings.append(time.perf_counter()-start)
        assert actual == expected
    return {'seconds': timings, 'result': expected}


def main(engine, case, output, repeats):
    sys.path.insert(0, str(engine.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.config import Settings
    from sn_slicer.deformation import _repair_constraints
    from sn_slicer.homogeneity import homogeneous_regions
    from sn_slicer.preparation import certify_chunks

    file = Path(__file__).resolve().parents[2] / 'tests' / 'Examples' / 'test_recorded_partition_v110.py'
    witness, chunks = runpy.run_path(str(file))['recorded_partition']()
    settings = Settings.model_validate(witness['settings'])
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kwargs: None, set_state=lambda *args: None)
    source = SimpleNamespace(volume=witness['source_volume_mm3'])

    def partition():
        result = certify_chunks(chunks, source, settings, audit)
        return {'overlap_mm3': result['overlap_volume'], 'eligible': [r['id'] for r in result['chunks']
                                                                         if r['preparation_eligible']]}

    def sections():
        return [[region.record() for region in homogeneous_regions(chunk.mesh, settings, audit)] for chunk in chunks]

    with np.load(case) as data:
        cells = data['cells'][:180]
        points = data['warped'][cells]
        original = data['original'][cells]
        old = (original[:, 1:]-original[:, :1]).transpose(0, 2, 1)
        _, indices = np.unique(cells, return_inverse=True)
        indices = indices.reshape(cells.shape)
        count = int(indices.max())+1
        basis = _repair_constraints(points, indices, np.linalg.det(old), count, audit, .4)
        queries = np.random.default_rng(51).uniform(-.01, .01, (40, 3*count))

    def repair():
        digest = hashlib.sha256()
        for displacement in queries:
            digest.update(basis(displacement).tobytes())
            digest.update(basis(displacement, True).tobytes())
        return digest.hexdigest()

    workloads = {name: measure(task, repeats) for name, task in
                 [('partition', partition), ('sections', sections), ('determinant_residual_and_jacobian', repair)]}
    output.write_text(json.dumps({'revision': ALGORITHM_REVISION, 'workloads': workloads}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    CLI = argparse.ArgumentParser(description=__doc__)
    CLI.add_argument('engine', type=Path)
    CLI.add_argument('captured_case', type=Path)
    CLI.add_argument('output', type=Path)
    CLI.add_argument('--repeats', type=int, default=5)
    args = CLI.parse_args()
    main(args.engine, args.captured_case, args.output, args.repeats)
