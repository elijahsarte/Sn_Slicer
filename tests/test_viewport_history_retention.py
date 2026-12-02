"""Headless tests of viewport batches; native PolyData smoke check is separate."""
from types import SimpleNamespace
import numpy as np
import pytest
from sn_slicer.rendering import PathBatches
from sn_slicer.replay_view import ReplayView
from sn_slicer import rendering


class Plotter:
    def __init__(self): self.actors = []
    def add_mesh(self, data, **kwargs):
        actor = SimpleNamespace(data=data, user_matrix=None, prop=SimpleNamespace(line_width=kwargs['line_width']))
        actor.mapper = SimpleNamespace(SetInputData=lambda value: setattr(actor, 'data', value))
        self.actors.append(actor)
        return actor
    def remove_actor(self, actor, **kwargs):
        self.actors = [a for a in self.actors if a is not actor]


@pytest.fixture
def headless(monkeypatch):
    # Validate state and exact coordinates, not PyVista/Qt rasterization.
    monkeypatch.setattr(rendering, 'line_mesh', lambda p: ('lines', p.copy()))
    monkeypatch.setattr(rendering, 'bead_mesh', lambda p, n, w, h: ('beads', p.copy()))
    return Plotter()


def command(i, mode='rotary'):
    return {'point': [float(i), 0., float(i//16)], 'normal': [0.,0.,1.],
            'kind': 'travel' if mode == 'transition' else 'extrude', 'mode': mode, 'role':'wall'}


def test_live_prior_chunks_retained_across_detail_limit(headless):
    paths = PathBatches(headless, {'rotary':'orange','conventional':'green'}, limit=16, batch_size=4, preserve_history=True)
    for i in range(16): paths.append('rotary', [i,0,0], [i+1,0,0], kind='extrude')
    paths.flush(np.eye(4)); first = headless.actors[0]
    for i in range(16,64): paths.append('conventional', [i,0,10], [i+1,0,10], kind='extrude')
    bed = np.eye(4); bed[2,3]=20
    paths.flush(bed)
    assert first in headless.actors and first.data[0] == 'lines'
    assert paths.counts() == {'rotary':16,'conventional':48}
    assert paths.retained <= 16 and sum(b['count'] for b in paths.history)==48
    np.testing.assert_array_equal(first.data[1], [[i,0,0] for j in range(4) for i in (j,j+1)])
    assert all(a.user_matrix is bed for a in headless.actors)
    paths.set_visible('rotary',False); assert not first.visibility
    paths.set_visible('rotary',True); assert first.visibility
    paths.clear(); assert not headless.actors and not paths.history and not paths.batches


def test_index_seek_backwards_then_forward_and_reuse_old_blocks(headless):
    index=ReplayView()
    for i in range(90): index.motion(i,command(i,'rotary' if i<30 else 'conventional'))
    paths=PathBatches(headless, {'rotary':'orange','conventional':'green'}, limit=16, batch_size=4, preserve_history=True)
    _,start,end=index.window(60,paths.limit); paths.seek(index,start,end);paths.flush()
    first=paths.history[0]['actor']
    _,start,end=index.window(89,paths.limit);paths.seek(index,start,end);paths.flush()
    assert paths.history[0]['actor'] is first and sum(paths.counts().values()) == 89
    _,start,end=index.window(7,paths.limit);paths.seek(index,start,end);paths.flush()
    assert not paths.history and sum(paths.counts().values())==7
    assert all(b['points'].max()<=7 for b in paths.batches)
    _,start,end=index.window(89,paths.limit);paths.seek(index,start,end);paths.flush()
    assert sum(paths.counts().values())==89
    # Different run at same positions must never reuse old geometry.
    other=ReplayView()
    for i in range(90):
        c=command(i);c['point'][1]=5;other.motion(i,c)
    paths.seek(other,start,end);paths.flush()
    assert all(np.all(b['points'][:,1]==5) for b in paths._all_batches())


def test_live_after_compact_replay_seek_does_not_lose_history(headless):
    index=ReplayView()
    for i in range(50): index.motion(i,command(i))
    paths=PathBatches(headless, {'rotary':'orange'}, limit=16, batch_size=4, preserve_history=True)
    _,start,end=index.window(49,paths.limit);paths.seek(index,start,end);paths.flush()
    for i in range(50,80):
        a,b=command(i-1)['point'],command(i)['point'];paths.append('rotary',a,b,kind='extrude');index.motion(i,command(i))
    assert paths.counts()['rotary']==79
    _,start,end=index.window(79,paths.limit);paths.seek(index,start,end);paths.flush()
    assert paths.counts()['rotary']==79
    assert all(b['normals'] is None for b in paths.history)
    assert sum(b['count'] for b in paths.batches)<=16


def test_native_line_mesh_exact_disconnected_cells():
    pytest.importorskip('pyvista')
    points=np.array([[0.,0.,0.],[1.,0.,0.],[5.,0.,0.],[6.,0.,0.]])
    mesh=rendering.line_mesh(points)
    np.testing.assert_array_equal(mesh.lines,[2,0,1,2,2,3])
    np.testing.assert_array_equal(mesh.points,points)


def test_shortcut_instruction_blocks_advance_without_erasing_old_paths(headless):
    index = ReplayView()
    def record(i):
        return dict(command(i), joints=[float(i),0.,0.], seconds=1., extrusion=.1,
                    chunk='generated',layer=0,bead_height=.4)
    for i in range(30): index.motion(i,record(i))
    paths=PathBatches(headless, {'rotary':'orange','interpolated':'purple'}, limit=16, batch_size=4, preserve_history=True)
    _,start,end=index.window(29,paths.limit);paths.seek(index,start,end);paths.flush()
    block={'template':[record(30),record(31)],'copies':20,'height':.4,'first_copy':0,'layer_step':1}
    index.event(30,{'stage':'instruction_cycle','data':{'block':block}})
    _,start,end=index.window(30,paths.limit);paths.seek(index,start,end);paths.flush()
    assert paths.counts()=={'rotary':29,'interpolated':40}
    assert sum(b['count'] for b in paths.history)==53
    index.event(31,{'stage':'chunk_complete','data':{'already_indexed':True},'visual':{'instruction':record(31)}})
    assert index.window(30,paths.limit)==index.window(31,paths.limit)
