"""Compare native extraction and indexed reuse on recorded tetrahedral domains."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np
import pyvista as pv
import trimesh


def benchmark(archive, key, samples):
    from sn_slicer.field import _TetrahedralBoundary

    with np.load(archive) as source:
        points, cells = source[key], source['cells']
    leading_counts = np.full((len(cells), 1), 4)
    grid = pv.UnstructuredGrid(np.hstack((leading_counts, cells)).ravel(),
                               np.full(len(cells), int(pv.CellType.TETRA), dtype=np.uint8), points)
    coordinates = [points*[1.+i/100., 1.-i/200., 1.+i/150.]+i/100. for i in range(12)]

    def legacy(points):
        candidate = pv.UnstructuredGrid(grid.cells, grid.celltypes, points)
        surface = candidate.extract_surface(algorithm="dataset_surface").triangulate()
        mesh = trimesh.Trimesh(surface.points, surface.faces.reshape(-1, 4)[:, 1:])
        if mesh.volume < 0.:
            mesh.invert()
        return mesh

    def witness(builder):
        digest = hashlib.sha256()
        for position in coordinates:
            mesh = builder(position)
            for result in (mesh.vertices, mesh.faces, np.array([mesh.volume])):
                digest.update(result.tobytes())
        return digest.hexdigest()

    indexed = _TetrahedralBoundary(grid)
    expected = witness(legacy)
    assert witness(indexed.mesh) == expected and indexed.remap is not None
    timings = {'native': [], 'indexed': []}
    for i in range(samples):
        methods = [('native', legacy), ('indexed', indexed.mesh)]
        for label, builder in methods if i%2 == 0 else reversed(methods):
            start = perf_counter()
            actual = witness(builder)
            timings[label].append(perf_counter()-start)
            assert actual == expected
    medians = {key: statistics.median(times) for key, times in timings.items()}
    return {'cells': len(cells), 'points': len(points), 'surfaces_per_sample': len(coordinates),
            'times_s': timings, 'median_s': medians, 'sha256': expected,
            'throughput': {name: len(coordinates)/duration for name, duration in medians.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('archives', type=Path, nargs='+')
    parser.add_argument('--samples', type=int, default=7)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    results = [benchmark(path, 'original', args.samples) for path in args.archives]
    args.output.write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
