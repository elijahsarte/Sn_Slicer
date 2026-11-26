"""Compare cold physical layer-spacing queries on a native prepared domain."""

import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np


def capture(journal, prepared, output):
    from sn_slicer.preparation import read_paths
    from sn_slicer.snapshot import StateReader

    reader = StateReader(journal)
    try:
        domain = reader.state('field')
    finally:
        reader.db.close()
    rows = []
    for path, mapped in islice(read_paths(prepared), 100):
        thickness = path.thickness if path.thickness is not None else .4
        rows.extend(np.column_stack((mapped.points, mapped.normals, mapped.source_points,
                                     np.full(len(mapped.points), thickness))))
    np.savez_compressed(output, original=domain['original'], warped=domain['warped'], cells=domain['cells'],
                        jacobians=domain['jacobians'], queries=np.asarray(rows))


def benchmark(engine, workload, output, repeats):
    sys.path.insert(0, str(engine.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.field_spacing import LayerSpacing

    with np.load(workload) as data:
        inputs = [data[k] for k in ('original', 'warped', 'cells', 'jacobians')]
        queries = data['queries']
    spacing = LayerSpacing(*inputs, gap_allowance=.05)
    trials = []
    digest = None
    for _ in range(repeats):
        spacing.cache.clear()
        start = perf_counter()
        values = np.asarray([spacing.height(row[:3], row[3:6], row[6:9], row[9]) for row in queries])
        trials.append(perf_counter()-start)
        witness = hashlib.sha256(values.tobytes()).hexdigest()
        if digest is not None and witness != digest:
            raise RuntimeError('Repeated calculation produced a different physical height')
        digest = witness
    median = statistics.median(trials)
    report = {'revision': ALGORITHM_REVISION, 'queries': len(queries), 'samples_s': trials,
              'median_s': median, 'queries_per_second': len(queries)/median, 'height_sha256': digest,
              'minimum_height_mm': float(values.min()), 'maximum_height_mm': float(values.max())}
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='run', required=True)
    save = commands.add_parser('capture')
    take = commands.add_parser('benchmark')
    for command, args in ((save, ('journal', 'prepared', 'output')), (take, ('engine', 'workload', 'output'))):
        for position in args:
            command.add_argument(position, type=Path)
    take.add_argument('--repeats', type=int, default=5)
    args = cli.parse_args()
    if args.run == 'capture':
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        capture(args.journal, args.prepared, args.output)
    else:
        benchmark(args.engine, args.workload, args.output, args.repeats)
