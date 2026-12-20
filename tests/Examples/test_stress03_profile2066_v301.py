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


def test_logged_edge_47_replays_checked_endpoints_filament_and_access():
    """Native .301 v522 checkpoint 812. Recheck FK and logged bead geometry."""
    from sn_slicer.config import Machine
    from sn_slicer.deposition_recovery import seam_overlap
    from sn_slicer.kinematics import Kinematics

    fixtures = Path(__file__).parent/'fixtures'
    manifest = json.loads((fixtures/'stress03_native_settings_v107.json').read_text())
    machine = Machine.model_validate(manifest['machine'])
    kinematics = Kinematics(machine)
    with gzip.open(fixtures/'stress03_profile2066_v301.json.gz', 'rt') as f:
        s = json.load(f)['state']
    with np.load(fixtures/'stress03_profile2066_2_v301.npz') as blocked:
        targets = list(zip(blocked['targets'], blocked['radii']))
    with np.load(fixtures/'stress03_accepted2066_v301.npz') as accepted:
        beads = list(zip(accepted['centers'], accepted['axes'], accepted['halves']))
        assert len(beads) == 3
        assert all(seam_overlap(a, b) for a, b in zip(beads, beads[1:]))
        assert not any(_contains_ball(bead, x, r) for bead in beads for x, r in targets)
        a, b = np.asarray(s['points'][46:48])
        u, _, amounts = height_profile_intervals(np.asarray(s['physical_heights'][46:48]),
            s['scales'][46:48], s['amounts'][46], s['thickness'])
        np.testing.assert_allclose(accepted['extrusion'], amounts, rtol=1e-9, atol=1e-12)
        for i, (center, axes, half) in enumerate(beads):
            q0, q1 = accepted['q0'][i], accepted['q1'][i]
            assert np.all(np.minimum(q0, q1) >= kinematics.minimum)
            assert np.all(np.maximum(q0, q1) <= kinematics.maximum)
            points, _ = kinematics.part_poses(np.stack([q0,q1]))
            expected = a + u[i:i+2,None]*(b-a)
            np.testing.assert_allclose(points, expected, atol=1e-9, rtol=0.)
            np.testing.assert_allclose(center+axes[:,2]*half[2], points.mean(axis=0), atol=1e-9, rtol=0.)
            assert 2*half[2] == pytest.approx(accepted['height'][i])
            volume = accepted['extrusion'][i]*np.pi*(machine.filament_diameter/2)**2
            assert 8*np.prod(half) == pytest.approx(volume, rel=1e-9)
