from types import SimpleNamespace

import numpy as np

from sn_slicer.rendering import PathBatches, bead_mesh


def test_completed_batches_are_reused_and_old_geometry_is_unloaded():
    class Plotter:
        def __init__(self): self.actors = []
        def add_mesh(self, data, **kwargs):
            actor = SimpleNamespace(mapper=SimpleNamespace(SetInputData=lambda value: None), user_matrix=None)
            self.actors.append(actor); return actor
        def remove_actor(self, actor, **kwargs): self.actors.remove(actor)
    plotter = Plotter(); paths = PathBatches(plotter, {"rotary":"orange"}, limit=256, batch_size=64)
    for i in range(128): paths.append("rotary", [i,0,0], [i+1,0,0])
    paths.flush(np.eye(4)); first_actor = plotter.actors[0]
    paths.append("rotary", [128,0,0], [129,0,0]); paths.flush(np.eye(4))
    assert plotter.actors[0] is first_actor
    for i in range(129,10000): paths.append("rotary", [i,0,0], [i+1,0,0])
    paths.flush(np.eye(4))
    assert paths.retained <= 256
    assert len(paths.batches) <= 5 and len(plotter.actors) <= 5
    assert first_actor not in plotter.actors
    paths.clear(); assert not plotter.actors and not paths.batches


def test_bead_faces_meet_at_full_density_and_follow_build_normal():
    mesh = bead_mesh(np.array([[0., 0., .4], [2., 0., .4],
                               [0., .45, .4], [2., .45, .4]]),
                     np.array([[0., 0., 1.], [0., 0., 1.]]), .45, .4)
    first, second = mesh.points[:8], mesh.points[8:]
    assert np.isclose(first[:, 1].max(), second[:, 1].min())
    np.testing.assert_allclose(mesh.bounds, [0, 2, -.225, .675, 0, .4])
    assert mesh.n_cells == 12
    tilted = bead_mesh(np.array([[0., .4, 0.], [2., .4, 0.]]),
                       np.array([[0., 1., 0.]]), .45, .4)
    np.testing.assert_allclose(tilted.bounds, [0, 2, 0, .4, -.225, .225])


def test_replay_keeps_bead_orientation_and_physical_dimensions():
    from sn_slicer.replay_view import ReplayView

    index = ReplayView()
    for i in range(2):
        index.motion(i, {"point": [i*2., .3, 0.], "normal": [0., 1., 0.],
                         "kind": "extrude", "mode": "conventional", "role": "solid"})
    meshes = []

    def add_mesh(data, **kwargs):
        meshes.append(data)
        assert kwargs["opacity"] == 1
        return SimpleNamespace(user_matrix=None, mapper=None)

    paths = PathBatches(SimpleNamespace(add_mesh=add_mesh), {"conventional": "green"})
    paths.set_dimensions(.6, .3)
    paths.seek(index, 0, 1)
    paths.flush()
    np.testing.assert_allclose(meshes[0].bounds, [0, 2, 0, .3, -.3, .3])


def test_adjusted_orientation_and_future_modes_draw_live_and_after_seek():
    from sn_slicer.gui import COLORS
    from sn_slicer.replay_view import ReplayView
    meshes=[]
    def add_mesh(data, **kwargs):
        meshes.append(data)
        return SimpleNamespace(mapper=SimpleNamespace(SetInputData=lambda value:None),user_matrix=None)
    plotter=SimpleNamespace(add_mesh=add_mesh,remove_actor=lambda *a,**k:None)
    # An older palette must also draw a newly encountered deposition mode.
    paths=PathBatches(plotter,{'conventional':'green'})
    for mode in ('quality_fallback','future_mode'):
        paths.append(mode,[0,0,.4],[2,0,.4],role='wall',kind='extrude')
    paths.flush();paths.flush()
    assert len(meshes)==2 and all(not b['dirty'] for b in paths.batches)
    index=ReplayView()
    index.motion(0,{'point':[0,0,.4],'normal':[0,0,1],'kind':'travel','mode':'transition'})
    index.motion(1,{'point':[2,0,.4],'normal':[0,0,1],'kind':'extrude','mode':'quality_fallback','role':'wall'})
    replay=PathBatches(plotter,COLORS);replay.seek(index,0,1);replay.flush()
    assert replay.counts()['quality_fallback']==1 and len(meshes)==3
    replay.set_visible('quality_fallback',False)
    assert not replay.batches[0]['actor'].visibility
