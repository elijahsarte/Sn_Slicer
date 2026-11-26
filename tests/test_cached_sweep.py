"""A verified old sphere prefix cannot hide a newly colliding bead."""

import numpy as np

from sn_slicer.audit import Audit
from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Settings, default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points


def test_cached_sweep_checks_every_new_sphere(tmp_path):
    kin = Kinematics(default_machine())
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    world = CollisionWorld(kin, settings, audit)
    q = kin.home
    pose = kin.forward(q)
    prefixes = []
    full_check = world.check_pose

    def observe(state, contact=None, **options):
        prefixes.append(options.get("_sphere_prefix"))
        return full_check(state, contact, **options)

    def append(center):
        world.centers.append(center)
        world.radii.append(.3)
        world._include_material(np.asarray([center]), np.asarray([.3]))

    try:
        world.check_pose = observe
        append(np.array([1000., 1000., 1000.]))
        assert world.sweep(q, q).clear
        append(np.array([-1000., -1000., -1000.]))
        assert world.sweep(q, q).clear
        assert 1 in prefixes

        component = kin.machine.tool
        part_frame = np.linalg.inv(pose.frames[kin.machine.bed]) @ pose.frames[component]
        occupied = transform_points(part_frame, world.bounds[component].mean(axis=0))
        append(occupied)
        prefixes.clear()
        outcome = world.sweep(q, q)
        reference = full_check(pose)
        assert not outcome.clear and outcome.pair == reference.pair
        assert prefixes == [2, None]
    finally:
        audit.close()
