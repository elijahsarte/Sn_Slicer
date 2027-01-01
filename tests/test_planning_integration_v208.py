"""Fresh-run integration regressions and physical decision boundaries."""
from types import SimpleNamespace as NS
import sqlite3
import numpy as np
import pytest

from sn_slicer import field_charts
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.deposition_resolution import exact_straight_wall_indices
from sn_slicer.failure_reasons import ReasonCounts
from sn_slicer.future_access import (_contains_ball, future_targets, local_access_scope,
                                     local_short_targets, preserves_local_access)
from sn_slicer.height_profile import height_profile_intervals
from sn_slicer.instruction_shortcuts import PathCursor
from sn_slicer.live_status import owner_status
from sn_slicer.planner import _normal_search_directions
from sn_slicer.snapshot import algorithm_trace_window, trace_instruction_at


@pytest.mark.parametrize('change', ['none','corner','flow','normal','marker','rate','limit'])
def test_affine_merge(change):
    source = np.array([[0.,0.,0.],[.25,0.,0.],[.5,0.,0.]])
    points = source[:,[1,0,2]].copy()
    normals = np.tile([0.,0.,-1.], (3,1))
    scales = np.ones(3)
    if change == 'corner': points[1,0] += 1e-9
    if change == 'flow': scales[1] = 1.001
    if change == 'normal': normals[1,0] = 1e-9
    if change == 'marker': points[1] = points[0]
    if change == 'rate': points[1,1] = .2
    indices = exact_straight_wall_indices(source, points, normals, scales,
                                          .4 if change == 'limit' else .5)
    assert list(indices) == ([0,2] if change == 'none' else [0,1,2])


def test_target_ball_strict_containment_with_rotated_round_end():
    axes = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    bead = np.zeros(3), axes, np.array([1.,.2,.1])
    assert _contains_ball(bead, np.array([0.,1.1,0.]), .05)
    assert not _contains_ball(bead, np.array([.14,1.14,0.]), .05)
    assert not _contains_ball(bead, np.array([0.,0.,.05]), .05)


def test_scope_restored_and_private_suffix_only():
    p = NS(audit=NS(emit=lambda *a,**kw:None), _local_future_access_targets=('saved',))
    bead = np.zeros(3), np.eye(3), np.array([1.,.2,.1])
    trial = NS(b=1,planner=NS(support=NS(beads=[bead])))
    with pytest.raises(RuntimeError):
        with local_access_scope(p, [(4,np.zeros(3),.08)]):
            assert preserves_local_access(p,trial)
            trial.planner.support.beads.append(bead)
            assert not preserves_local_access(p,trial)
            raise RuntimeError()
    assert p._local_future_access_targets == ('saved',)


def test_peek_preserves_order_and_applies_transform():
    mapped = NS(thickness_scales=np.ones(2), points=np.array([[0.,0.,0.],[1.,0.,0.]]))
    cursor = PathCursor([(None,mapped),(None,mapped)])
    matrix = np.eye(4)
    matrix[0,3] = 5
    targets = future_targets(cursor,NS(to_part=matrix),None,mapped,Settings())
    assert [point[0] for _,point,_ in targets] == [5,6]
    assert [i for i,_ in cursor] == [0,1]


def test_continuation_and_return_are_distinct():
    points = np.array([[0.,0.,0.],[1.,0.,0.],[1.1,0.,0.],[1.,.1,0.]])
    targets = local_short_targets(points,np.arange(1,4),0,Settings(),7)
    assert len(targets)==1 and np.array_equal(targets[0][1],points[-1])


def test_curved_forward_stroke_is_still_continuation():
    points = np.array([[0.,0.,0.],[1.,0.,0.],[1.04,.01,0.],[1.06,.03,0.],[1.07,.06,0.]])
    assert local_short_targets(points,np.arange(1,len(points)),0,Settings(),7)==()
    loop = np.array([[0.,0.,0.],[1.,0.,0.],[1.1,0.,0.],[1.02,.03,0.]])
    targets = local_short_targets(loop,np.arange(1,len(loop)),0,Settings(),7)
    assert len(targets)==1 and np.array_equal(targets[0][1],loop[-1])


def test_normal_search_directions_cover_oblique_support_azimuths():
    def degrees(a,b):
        return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1.,1.))))
    normal = np.array([-0.5232126196444686,0.8204137196182867,-0.23058595643893814])
    normals = list(_normal_search_directions(normal))
    assert all(abs(np.linalg.norm(n)-1.)<1e-12 for n in normals)
    assert abs(degrees(normals[0],normal)-6.)<1e-9
    tilted = [n for n in normals if 14.<=degrees(n,normal)<=16.]
    toward = np.array([0.,0.,1.])-normal*normal[2]
    toward /= np.linalg.norm(toward)
    assert min(degrees(n,toward) for n in tilted)<76.
    assert max(degrees(n,toward) for n in tilted)>104.
    oblique = np.array([-0.4111,0.8141,-0.4102]);oblique/=np.linalg.norm(oblique)
    assert min(degrees(n,oblique) for n in normals)<5.


def test_integrated_profile():
    u,h,e = height_profile_intervals([.2,.25],[1.,2.],3.,.2)
    assert np.sum(e) == pytest.approx(3.)
    np.testing.assert_allclose(np.cumsum(e), (2*u+u*u)[1:])
    assert max(np.diff(h)) <= .0025+1e-12


def test_reason_tree_is_stable():
    reasons = ReasonCounts()
    reasons.add('COLLISION',pair=['a','b'])
    earlier = reasons.records()
    reasons.add('COLLISION',pair=['c','d'])
    failure = PlanningError('ROUTE','declined',causes=reasons.records())
    assert failure.as_reason()['causes'][0]['count']==2
    assert earlier[0]['count']==1


def test_geometry_budget_scoped(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(field_charts,'monotonic',lambda:clock[0])
    def search(chunk,settings,audit):
        clock[0] += 3
        audit.checkpoint()
        return audit
    monkeypatch.setattr(field_charts,'_search_field_chart',search)
    audit = NS(checkpoint=lambda:None)
    with pytest.raises(PlanningError) as error:
        field_charts.prepare_field_chart(None,Settings(field_search_time_limit=2),audit)
    assert error.value.code == 'FIELD_SEARCH_TIME_LIMIT'
    assert field_charts.prepare_field_chart(None,Settings(field_search_time_limit=0),audit) is audit
    scoped = field_charts.prepare_field_chart(None,Settings(field_search_time_limit=4),audit)
    clock[0] += 30
    scoped.checkpoint()


def test_owner_status_ignores_geometry_messages():
    assert owner_status(dict(stage='section',context=dict(evaluation='parallel_preparation'))) is None
    assert owner_status(dict(stage='wait',message='Preparing branch',context=dict(layer=0))) == ('Preparing branch','layer 0')


def test_cycle_window_and_sparse_sequences():
    db = sqlite3.connect(':memory:')
    db.executescript("""CREATE TABLE instructions(idx INTEGER PRIMARY KEY,sequence INTEGER);
        INSERT INTO instructions VALUES(0,2),(1,8),(2,8);
        CREATE TABLE events(sequence INTEGER PRIMARY KEY,elapsed REAL,stage TEXT,level TEXT,message TEXT);
        INSERT INTO events VALUES(2,1,'instruction','INFO','a'),(4,2,'ik','DEBUG','b'),
        (6,3,'ik','DEBUG','c'),(8,4,'instruction_cycle','INFO','d');""")
    reader = NS(db=db)
    assert trace_instruction_at(reader,4)==1
    window = algorithm_trace_window(reader,8,2,previous=0)
    assert [g['count'] for g in window['groups']]==[2,1]
    assert algorithm_trace_window(reader,8,2,limit=2)['after_sequence']==4
    db.close()
