"""Compare production sections with oriented triangle integrals on verified STLs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sn_slicer.audit import PlanningError
from sn_slicer.geometry import load_document, section


def directed_cuts(mesh, z):
    """Intersect each transverse triangle in consistent boundary order."""
    heights = mesh.vertices[:, 2]
    if np.min(np.abs(heights - z)) <= 1e-8:
        raise ValueError("Plane too close to a vertex for transverse reference")
    above = heights[mesh.faces] > z
    active = above.any(axis=1) & ~above.all(axis=1)
    faces = mesh.faces[active]
    above = above[active]
    # Each oriented triangle crosses upwards once and downwards once.
    def crossing(mask):
        row, col = np.nonzero(mask & ~np.roll(mask, -1, axis=1))
        a = mesh.vertices[faces[row, col]]
        b = mesh.vertices[faces[row, (col + 1) % 3]]
        u = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        return a[:, :2] + u[:, None] * (b[:, :2] - a[:, :2])

    return crossing(above), crossing(~above)


def oriented_area(mesh, z):
    """Signed integral counts overlapping portions with multiplicity."""
    a, b = directed_cuts(mesh, z)
    return abs(float(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))) / 2


def winding_areas(mesh, z):
    """Partition the cut by winding to distinguish overlaps from missing rings.

    Polygonization only partitions the plane. Ray crossings are computed
    directly from the directed source triangle cuts at an interior point.
    """
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union

    a, b = directed_cuts(mesh, z)
    path = mesh.section(plane_origin=(0, 0, z), plane_normal=(0, 0, 1))
    if path is None:
        return {}
    lines = unary_union([LineString(r[:, :2]) for r in path.discrete])
    areas = {}
    for face in polygonize(lines):
        point = face.representative_point()
        side = ((b[:, 0] - a[:, 0]) * (point.y - a[:, 1])
                - (b[:, 1] - a[:, 1]) * (point.x - a[:, 0]))
        up = (a[:, 1] <= point.y) & (point.y < b[:, 1])
        down = (b[:, 1] <= point.y) & (point.y < a[:, 1])
        winding = int(np.count_nonzero(up & (side > 0)) - np.count_nonzero(down & (side < 0)))
        areas[winding] = areas.get(winding, 0.) + face.area
    return areas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--model', action='append', help='Numbered STL stem, repeatable')
    parser.add_argument('--height', type=float, action='append', help='Absolute height in mm, repeatable')
    args = parser.parse_args()
    failures = 0
    for record in json.loads((args.root / 'manifest.json').read_text())['models']:
        if args.model and record['id'] not in args.model:
            continue
        path = args.root / record['file']
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']:
                raise ValueError(f'Unexpected source bytes for {path.name}')
        try:
            mesh = load_document(path).mesh
        except PlanningError as exc:
            print(json.dumps(dict(model=path.name, error=exc.code)), flush=True)
            failures += 1
            continue
        heights = args.height or [float(mesh.bounds[1, 2] * fraction)
                                  for fraction in (.11317, .31721, .51123, .71327, .91131)]
        for z in heights:
            row = dict(model=path.name, height=z)
            try:
                expected = oriented_area(mesh, z)
                row['reference_mm2'] = expected
                region = section(mesh, z)
                row['actual_mm2'] = region.area
                row['ok'] = bool(region.is_valid and np.isclose(region.area, expected, atol=1e-7, rtol=1e-9))
                if not row['ok']:
                    areas = winding_areas(mesh, z)
                    row['area_by_winding_mm2'] = areas
                    row['odd_winding_mm2'] = sum(area for w, area in areas.items() if w % 2)
                    integral = abs(sum(w * area for w, area in areas.items()))
                    row['parity_verified'] = bool(
                        region.is_valid and np.isclose(integral, expected, atol=1e-7, rtol=1e-9)
                        and np.isclose(row['odd_winding_mm2'], region.area, atol=1e-7, rtol=1e-9))
                    # Keep the raw mismatch visible. Source overlaps require
                    # separate interpretation even when parity agrees.
            except (PlanningError, ValueError) as exc:
                row['error'] = getattr(exc, 'code', str(exc))
            failures += not row.get('ok', False)
            print(json.dumps(row), flush=True)
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
