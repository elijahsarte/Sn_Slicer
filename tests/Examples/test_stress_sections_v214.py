"""Fresh .214 horizontal cuts of the repository stress solids, before motion."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from sn_slicer.geometry import HorizontalSections, load_document, section
from tools.Examples.check_stress_sections import oriented_area


@pytest.mark.parametrize('number,expected', [
    ('03', (81., 222.1448403716381, 115.09445634830445, 82.18376384655795, 251.71170865212667)),
    ('04', (78.5935426586648, 161.4908855098118, 266.39260420109855, 189.55444541111586, 64.)),
])
def test_stress_section_integral_and_index(tmp_path, number, expected):
    source = Path(__file__).resolve().parents[2] / 'examples' / 'stress_15.zip'
    path = tmp_path / f'{number}.stl'
    with ZipFile(source) as bundle:
        records = json.loads(bundle.read('stress_15/manifest.json'))['models']
        record = next(item for item in records if item['id'] == number)
        data = bundle.read(f'stress_15/{path.name}')
    assert hashlib.sha256(data).hexdigest() == record['sha256']
    path.write_bytes(data)
    mesh = load_document(path).mesh
    cuts = HorizontalSections(mesh)
    for fraction, area in zip((.11317, .31721, .51123, .71327, .91131), expected, strict=True):
        height = mesh.bounds[1, 2] * fraction
        assert oriented_area(mesh, height) == pytest.approx(area, rel=1e-10)
        region = cuts(height)
        assert region.is_valid
        assert region.area == pytest.approx(area, rel=1e-10)
        assert region.symmetric_difference(section(mesh, height)).area < 1e-8


def test_overlapping_source_sections_distinguish_parity_from_multiplicity(tmp_path):
    """Dense .214 sweep found self-intersections and overlapping petal outlines."""
    from tools.Examples.check_stress_sections import winding_areas

    path = tmp_path / '11.stl'
    source = Path(__file__).resolve().parents[2] / 'examples' / 'stress_15.zip'
    with ZipFile(source) as bundle:
        data = bundle.read('stress_15/11.stl')
    assert hashlib.sha256(data).hexdigest() == '03173e56707a67231d412f39e926def5f610fb301ba004ff328d29fa7ff534de'
    path.write_bytes(data)
    mesh = load_document(path).mesh
    cuts = HorizontalSections(mesh)
    for z in (22.6, 23., 23.4, 23.8, 24.2):
        areas = winding_areas(mesh, z)
        integral = oriented_area(mesh, z)
        assert sum(w * a for w, a in areas.items()) == pytest.approx(integral, abs=1e-8)
        odd = sum(a for w, a in areas.items() if w % 2)
        assert cuts(z).area == pytest.approx(odd, abs=1e-8)
        if z == 24.2:
            assert max(areas) == 1
        else:
            assert areas[2] > 0 and integral > odd
        if z == 23.8:
            assert areas[2] == pytest.approx(.851879470138, abs=1e-9)
