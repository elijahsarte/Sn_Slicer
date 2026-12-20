"""Check the .116 terminal poses against the current continuous cone."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.support import MaterialSupport
from tools.Examples.check_stress04_clearance import verify


def test_recorded_terminal_poses_against_spheres_and_full_beads():
    """Run 20261126T082631-5992e565, boundary 27025, endpoint checks only."""
    base = Path(__file__).parent / 'fixtures' / 'stress04_edge18_material_order_v125'
    record = json.loads(base.with_suffix('.json').read_text())
    machine = Machine.model_validate(record['machine'])
    settings = Settings.model_validate(record['settings'])
    kinematics = Kinematics(machine)
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kw: None)
    world = CollisionWorld(kinematics, settings, audit)
    material = MaterialSupport(settings, world.meshes.get(machine.bed))
    with np.load(base.with_suffix('.npz')) as data:
        centers, radii = data['centers'], data['radii']
        world.centers.extend(centers)
        world.radii.extend(radii)
        world._include_material(centers, radii)
        material.beads.extend(zip(data['bead_centers'], data['bead_axes'], data['bead_halves']))
        poses = [kinematics.forward(q) for q in data['joints']]
    assert [len(centers), len(material.beads)] == record['terminal_sizes']
    target = np.asarray(record['target'])
    pair = tuple(record['recorded_pair'])
    proxy = [world.check_pose(pose, target) for pose in poses]
    assert [i for i, result in enumerate(proxy) if result.clear] == [1, 2]
    assert all(result.pair == pair for result in proxy if not result.clear)
    material.finish_bulk_load()
    world.register_material_geometry(material)
    certificates = list(verify((1, 2, 4)))
    assert [i for i, *_ in certificates] == [1, 2, 4]
    for _, count, bead, gap, required in certificates:
        assert count == len(material.beads) and bead == 20158
        assert gap > required == machine.clearance
    exact = [world.check_pose(pose, target) for pose in poses]
    assert [i for i, result in enumerate(exact) if result.clear] == [1, 2, 4]
    assert all(result.pair == pair for result in exact if not result.clear)
    # Independently require the strict real-bead path for all three clear poses.
    world.settings = settings.model_copy(update={'strict_cone_tip_clearance': True})
    for index in (1, 2, 4):
        assert world.check_pose(poses[index], target).clear
