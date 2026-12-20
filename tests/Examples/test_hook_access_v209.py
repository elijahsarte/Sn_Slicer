"""Chronological midpoint witness from a fresh v209 default-machine slice.

Run 20261219T045107-64ba3fa7 stopped in chunk-003, layer 0, contour 1,
point 3, at command index 4958. The arrays are the exact material pages
decoded at this boundary. Their prefixes were compared element by element
against the earlier checkpoints at 4951 and 4952. A single posture changing
clearance cannot establish the feasibility of a whole stroke or contour.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.audit import Audit
from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.support import MaterialSupport


FIXTURE = Path(__file__).parent / 'fixtures' / 'hook_access_v209'


@pytest.mark.parametrize('command,clear', [(4951, True), (4952, False), (4958, False)])
def test_midpoint_access_with_exact_bead_prefix(tmp_path,command,clear):
    record = json.loads((FIXTURE/'record.json').read_text())
    source = Path(__file__).parents[2]/'examples'/'hook.stl'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == record['source_sha256']
    sphere_count, bead_count = record['prefix_lengths'][record['commands'].index(command)]
    settings = Settings.model_validate(record['settings'])
    kin = Kinematics(Machine.model_validate(record['machine']))
    audit = Audit(settings,directory=tmp_path)
    try:
        world = CollisionWorld(kin,settings,audit)
        support = MaterialSupport(settings,world.meshes.get(kin.machine.bed))
        with np.load(FIXTURE/'material.npz',allow_pickle=False) as arrays:
            centers = arrays['centers'][:sphere_count]
            radii = arrays['radii'][:sphere_count]
            world.centers.extend(centers)
            world.radii.extend(radii)
            world._include_material(centers,radii)
            support.beads.extend(zip(*(arrays[key][:bead_count] for key in ('bead_centers','axes','halves')),strict=True))
        support.finish_bulk_load()
        world.register_material_geometry(support)
        assert world.has_material_geometry()
        assert (len(world.centers),len(support.beads)) == (sphere_count,bead_count)
        target = np.mean(record['edge'],axis=0)
        np.testing.assert_allclose(target,record['failure']['point'],atol=1e-12,rtol=0)
        pose = kin.forward(np.asarray(record['q']))
        bed = pose.frames[kin.machine.bed]
        np.testing.assert_allclose(pose.tip,bed[:3,:3]@target+bed[:3,3],atol=1e-7,rtol=0)
        result = world.check_pose(pose,target)
        assert result.clear == clear
        if not clear:
            assert result.pair == (kin.machine.tool,'printed_material')
    finally:
        audit.close()
