"""Large sphere padding stays in the historical block that contains it."""
import numpy as np
from scipy.spatial import cKDTree

from sn_slicer.audit import Audit
from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Settings, default_machine
from sn_slicer.kinematics import Kinematics


def test_per_block_padding_keeps_large_spheres_and_small_pending_tail(tmp_path):
    settings = Settings(record_state=False)
    audit = Audit(settings, tmp_path)
    try:
        rng = np.random.default_rng(942)
        world = CollisionWorld(Kinematics(default_machine()), settings, audit)
        points = rng.uniform(-7, 7, (387, 3))
        radii = np.full(len(points), .22)
        points[200] = [3.8, 0., 0.]
        radii[200] = 4.2
        points[-1] = [.31, 0., 0.]
        world.centers.extend(points[:384])
        world.radii.extend(radii[:384])
        world._include_material(points[:384], radii[:384])
        world._index_pending()
        world.centers.extend(points[384:])
        world.radii.extend(radii[384:])
        world._include_material(points[384:], radii[384:])

        centers = np.array([[0., 0., 0.], [.7, 0., -.1]])
        covers = np.array([.2, .4])
        local, _ = world._nearby_many(centers, covers, material_padding=True)
        original, _ = world._nearby_many(centers, covers+world.maximum_bead_radius)
        contact = np.any(np.linalg.norm(points[:, None, :]-centers, axis=2) <= covers+radii[:, None], axis=1)
        assert contact[200] and contact[-1]
        assert np.all(cKDTree(local).query(points[contact])[0] == 0.)
        assert len(local) < len(original)
    finally:
        audit.close()


def test_remote_cover_balls_do_not_enter_the_tree_query(tmp_path):
    settings = Settings(record_state=False)
    audit = Audit(settings, tmp_path)
    try:
        world = CollisionWorld(Kinematics(default_machine()), settings, audit)
        points = np.zeros((256, 3))
        radii = np.full(len(points), .2)
        points[180] = [2., 0., 0.]
        radii[180] = 2.
        world.centers.extend(points)
        world.radii.extend(radii)
        world._include_material(points, radii)
        world._index_pending()
        level, = world._index_blocks
        spatial_tree = world._index_blocks[level][2]
        queries = []

        class RecordingTree:
            def query_ball_point(self, centers, radii, **kw):
                queries.append(centers.copy())
                return spatial_tree.query_ball_point(centers, radii, **kw)

        world._index_blocks[level] = points, radii, RecordingTree()
        centers = np.array([[-50., 0., 0.], [0., 0., 0.], [50., 0., 0.]])
        covers = np.array([1., .01, 1.])
        matched, sizes = world._nearby_many(centers, covers, material_padding=True)
        np.testing.assert_array_equal(queries[0], centers[1:2])
        np.testing.assert_array_equal(matched, points)
        np.testing.assert_array_equal(sizes, radii)
    finally:
        audit.close()
