"""Capture and benchmark exact parent-section checks from recorded source inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import shapely
import trimesh


class Captured(Exception):
    pass


def capture(workspace, inputs, output):
    from sn_slicer import field_substrate
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.audit import Audit
    from sn_slicer.chunks import decompose
    from sn_slicer.config import Settings
    from sn_slicer.field_charts import prepare_field_chart
    from sn_slicer.geometry import load_document

    data = json.loads((inputs / 'original-manifest.json').read_text(encoding='utf-8'))
    document = load_document(workspace / 'examples' / 'stress_15' / '04.stl')
    if data['source_sha256'] != document.digest:
        raise ValueError('Source differs from the recorded run')
    settings = Settings.model_validate(data['settings']).model_copy(update={'record_state': False})
    audit = Audit(settings, output)
    cases = []
    original = field_substrate.parent_witness

    def collect(candidate, original_points, cells, jacobians, normals, parent, *args, **kwargs):
        check = original(candidate, original_points, cells, jacobians, normals, parent, *args, **kwargs)

        def run(z, thickness, excess):
            start = time.perf_counter()
            valid = check(z, thickness, excess)
            elapsed = time.perf_counter()-start
            if elapsed >= .06 and len(cases) < 6:
                path = output / f'case-{len(cases)}.npz'
                np.savez_compressed(path, warped=candidate, original=original_points, cells=cells, jacobians=jacobians,
                                    normals=normals, parent_vertices=parent.vertices, parent_faces=parent.faces,
                                    excess=np.frombuffer(shapely.to_wkb(excess), dtype=np.uint8))
                cases.append({'file': path.name, 'height': z, 'thickness': thickness,
                              'valid': valid, 'tilt': kwargs.get('allow_tilt', False), 'seconds': elapsed})
                print(cases[-1], flush=True)
            if len(cases) == 6:
                raise Captured
            return valid

        return run

    try:
        chunks = decompose(document.mesh, settings, audit)
        field_substrate.parent_witness = collect
        try:
            prepare_field_chart(chunks[2], settings, audit)
        except Captured:
            pass
    finally:
        field_substrate.parent_witness = original
        audit.close()
        (output / 'cases.json').write_text(json.dumps({'source_revision': ALGORITHM_REVISION,
            'source_sha256': document.digest, 'settings': data['settings'], 'cases': cases}, indent=2), encoding='utf-8')


def benchmark(input_dir, output, repeats):
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.config import Settings
    from sn_slicer.field_substrate import parent_witness
    from sn_slicer.field_spacing import LayerDomain

    record = json.loads((input_dir / 'cases.json').read_text(encoding='utf-8'))
    settings = Settings.model_validate(record['settings'])
    results = []

    class Audit:
        def checkpoint(self):
            pass

    for case in record['cases']:
        with np.load(input_dir / case['file']) as arrays:
            original, cells = arrays['original'], arrays['cells']
            domain = LayerDomain(original, cells)
            parent = trimesh.Trimesh(arrays['parent_vertices'], arrays['parent_faces'], process=False)
            excess = shapely.from_wkb(arrays['excess'].tobytes())
            args = (arrays['warped'], original, cells, arrays['jacobians'], arrays['normals'], parent, settings, Audit())
        samples = []
        for _ in range(repeats):
            details = {}
            start = time.perf_counter()
            check = parent_witness(*args, details, layer_domain=domain, allow_tilt=case['tilt'])
            result = check(case['height'], case['thickness'], excess)
            elapsed = time.perf_counter()-start
            assert result == case['valid']
            normalized = json.dumps(details, sort_keys=True, default=lambda value: value.tolist())
            samples.append({'seconds': elapsed, 'result': result,
                            'witness_sha256': hashlib.sha256(normalized.encode()).hexdigest()})
        results.append({'case': case['file'], 'samples': samples})
    output.write_text(json.dumps({'revision': ALGORITHM_REVISION, 'results': results}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    tools = parser.add_subparsers(dest='action', required=True)
    record = tools.add_parser('capture')
    record.add_argument('input', type=Path)
    record.add_argument('output', type=Path)
    timing = tools.add_parser('measure')
    timing.add_argument('input', type=Path)
    timing.add_argument('output', type=Path)
    timing.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    if args.action == 'capture':
        args.output.mkdir(parents=True)
        capture(Path(__file__).resolve().parents[2], args.input, args.output)
    else:
        benchmark(args.input, args.output, args.repeats)
