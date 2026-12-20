"""Stress 03 .300 run 20261220T085238-2739bf9d, chunk 002 layer 156.

Checkpoint 38564 at 90544 commands, source edge 47 of contour 2066.
The first blocked piece is from the live failure. Both FK traces are
from probe 20261220T085712-67d440fd, which also reached the final piece.
This isolates proposal geometry. Native trials verify physical motion.
"""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sn_slicer.config import Settings
from sn_slicer.deposition_recovery import _profile_access_guides
from sn_slicer.future_access import _contains_ball
from sn_slicer.height_profile import height_profile_intervals
from sn_slicer.math3d import angle, unit
from sn_slicer.quality import deposition_height
from sn_slicer.support import MaterialSupport


@pytest.mark.parametrize('piece', [1, 2])
def test_profile_guide_leaves_all_sampled_targets_open_at_original_flow(piece):
    fixtures = Path(__file__).parent/'fixtures'
    with gzip.open(fixtures/'stress03_profile2066_v301.json.gz', 'rt') as f:
        record = json.load(f)
    s = record['state']
    i = record['point']
    assert i == s['ends'][46] == 47
    u, h, amounts = height_profile_intervals(
        np.asarray(s['physical_heights'][i-1:i+1]), s['scales'][i-1:i+1],
        s['amounts'][i-1], s['thickness'])
    assert len(amounts) == 3
    a, b = np.array(s['points'][i-1:i+1])
    n0, n1 = np.array(s['normals'][i-1:i+1])
    start, end = [a+v*(b-a) for v in u[piece:piece+2]]
    first, last = [unit(n0+v*(n1-n0)) for v in u[piece:piece+2]]
    with np.load(fixtures/f'stress03_profile2066_{piece}_v301.npz') as z:
        np.testing.assert_allclose(z['point'], end, atol=1e-12, rtol=0.)
        targets = tuple((2067, x, r) for x, r in zip(z['targets'], z['radii']))
        support = MaterialSupport.__new__(MaterialSupport)
        support.beads, support.bulk_loading, support._bead_limit = [], True, None
        for x, y, n in zip(z['trace'], z['trace'][1:], z['normals'][1:]):
            support.add(x, y, n, float(z['height']), float(z['width']))
    assert any(_contains_ball(bead, x, r) for bead in support.beads for _, x, r in targets)
    manifest = json.loads((fixtures/'stress03_native_settings_v107.json').read_text())
    diameter = manifest['machine']['filament_diameter']
    p = NS(machine=NS(filament_diameter=diameter), audit=NS(checkpoint=lambda:None),
           settings=Settings.model_validate(manifest['settings']), _future_access_targets=targets,
           _layer_thickness=max(h[piece:piece+2]))
    groups = list(_profile_access_guides(p, start, end, first, last, amounts[piece]))
    assert 0 < len(groups) <= 15
    assert all(0 < len(group) <= 3 for group in groups)
    if piece == 2:
        assert any(pitch != 0 for _, pitch, _ in groups[0])
    else:
        assert groups[0][0][1] == 0
    for group in groups:
        for _, _, guide in group:
            error = max(angle(guide, first), angle(guide, last))
            height = p._layer_thickness
            if error > p.settings.orientation_tolerance:
                height = deposition_height(height, error)
            width = amounts[piece]*np.pi*(diameter/2)**2/(np.linalg.norm(end-start)*height)
            support.add(start, end, guide, height, width)
            assert not any(_contains_ball(support.beads[-1], x, r) for _, x, r in targets)
