"""Native collision witness for the material deposited in a recorded contour."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.support import MaterialSupport


FIXTURES = Path(__file__).parent / 'fixtures'


def test_stress04_one_contour_closes_recorded_nozzle_clearance():
    name = 'stress04_edge18_material_order_v125'
    record = json.loads((FIXTURES / f'{name}.json').read_text(encoding='utf-8'))
    assert record['contours'] == [3, 4] and record['boundaries'] == [27005, 27025]
    machine = Machine.model_validate(record['machine'])
    settings = Settings.model_validate(record['settings'])
    kinematics = Kinematics(machine)
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kwargs: None)

    with np.load(FIXTURES / f'{name}.npz') as values:
        centers, radii = values['centers'], values['radii']
        beads = list(zip(values['bead_centers'], values['bead_axes'], values['bead_halves']))
        poses = [kinematics.forward(q) for q in values['joints']]
    target = np.asarray(record['target'])
    assert len(poses) == 61

    def check(sizes):
        sphere_count, bead_count = sizes
        world = CollisionWorld(kinematics, settings, audit)
        material = MaterialSupport(settings, world.meshes.get(machine.bed))
        world.centers.extend(centers[:sphere_count])
        world.radii.extend(radii[:sphere_count])
        world._include_material(centers[:sphere_count], radii[:sphere_count])
        material.beads.extend(beads[:bead_count])
        material.finish_bulk_load()
        world.register_material_geometry(material)
        return [world.check_pose(pose, target) for pose in poses]

    earlier = check(record['prefix_sizes'])
    later = check(record['terminal_sizes'])
    assert all(result.clear for result in earlier)
    assert all(not result.clear and result.pair == tuple(record['recorded_pair']) for result in later)
