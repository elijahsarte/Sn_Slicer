"""General arrival fairness and asymmetric retreat regressions."""
from contextlib import contextmanager
from types import SimpleNamespace
import json
from pathlib import Path
import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.routing import ArrivalSearch, affine_transit, find_route


class Audit:
    def __init__(self):
        self.events = []
        self.optional_depth = 0
    def checkpoint(self):
        pass
    def emit(self, *args, **kwargs):
        self.events.append(args)
    @contextmanager
    def optional_search_deadline(self, seconds):
        self.optional_depth += 1
        try:
            yield
        finally:
            self.optional_depth -= 1


def candidate(q):
    return SimpleNamespace(pose=SimpleNamespace(q=np.array(q,dtype=float)))


def test_quick_alternate_endpoint_before_exhaustive_detour():
    audit = Audit()
    calls = []
    p = SimpleNamespace(audit=audit, settings=Settings())
    def routes(q, point, normal):
        calls.append((tuple(q), p._arrival_quick_route))
        if q[0] == 0:
            return None
        return [q]
    p._travel_routes = routes
    s = ArrivalSearch(p, np.zeros(3), np.ones(3))
    assert s.quick(candidate([0,0]), 'rotary') is None
    assert len(s.pending)==1
    assert s.quick(candidate([1,0]), 'rotary') is not None
    assert calls==[((0.,0.), True),((1.,0.), True)]
    assert not p._arrival_quick_route


def test_bounded_detour_timeout_leaves_other_candidate_and_retry():
    audit = Audit()
    p = SimpleNamespace(audit=audit,settings=Settings())
    calls = []
    def routes(q, *_):
        if p._arrival_quick_route:
            return None
        calls.append(q[0])
        if q[0] == 0 and calls.count(0.) == 1:
            assert audit.optional_depth
            raise PlanningError('SEGMENT_TIME_LIMIT','optional detour timed out')
        return [q]
    p._travel_routes = routes
    s=ArrivalSearch(p,np.zeros(3),np.ones(3))
    for i in range(2): assert s.quick(candidate([i]),'rotary') is None
    assert s.deep_next() is None
    assert s.timed_out
    assert s.deep_next()[0].pose.q[0]==1
    assert s.retry_timed_out()
    assert s.deep_next(final=True)[0].pose.q[0]==0
    assert not s.retry_timed_out()
    assert calls==[0.,1.,0.]


def test_non_timeout_errors_are_not_swallowed():
    audit=Audit()
    p=SimpleNamespace(audit=audit,settings=Settings())
    def routes(*_): raise PlanningError('CANCELLED','stop')
    p._travel_routes=routes
    with pytest.raises(PlanningError) as exc:
        ArrivalSearch(p,np.zeros(3),np.ones(3)).quick(candidate([0]),'rotary')
    assert exc.value.code=='CANCELLED'
    assert not p._arrival_quick_route


def test_deep_next_probes_best_golden_ranked_pending_endpoint_first():
    audit = Audit()
    p = SimpleNamespace(audit=audit, settings=Settings())
    calls = []

    def routes(q, *_):
        calls.append((q[0], p._arrival_quick_route))
        return None if p._arrival_quick_route else [q]

    p._travel_routes = routes

    def ranked(x, score):
        return SimpleNamespace(pose=SimpleNamespace(q=np.array([x], dtype=float)),
                               score=score, orientation_error=0.)

    s = ArrivalSearch(p, np.zeros(3), np.ones(3))
    worse = ranked(0., (0., 0., 0., 1., 6.))
    better = ranked(1., (0., 0., 0., .5, 5.))
    assert s.quick(worse, 'conventional') is None
    assert s.quick(better, 'conventional') is None
    candidate, route, mode = s.deep_next()
    assert candidate is better and route and mode == 'conventional'
    assert calls == [(0., True), (1., True), (1., False)]


def test_exact_endpoint_is_not_retested_for_different_candidate_labels():
    p=SimpleNamespace(audit=Audit(),settings=Settings())
    calls=[]
    def routes(q,*_): calls.append(q);return None
    p._travel_routes=routes
    s=ArrivalSearch(p,np.zeros(3),np.ones(3))
    s.quick(candidate([1,2]),'rotary')
    s.quick(candidate([1,2]),'planar_fallback')
    assert len(calls)==1 and len(s.pending)==1


def machine():
    return Machine.model_validate(json.loads((Path(__file__).parent/'fixtures'/'recorded_eight_axis_machine_v23.json').read_text()))


def test_independent_retreats_on_declared_eight_axis_machine():
    kin=Kinematics(machine())
    start=kin.home.copy(); start[:3]=[0.,0.,20.]
    goal=start.copy(); goal[0]=6.
    p=SimpleNamespace(kinematics=kin,machine=kin.machine,settings=Settings(travel_lift=3.),audit=Audit(),
                      document=SimpleNamespace(mesh=SimpleNamespace(bounds=np.array([[-10,-10,0],[10,10,30]]))))
    tested=[]
    # A one-sided passage at each end: departures must move +Y,
    # arrivals must approach from +Z. The only bridge joins these retreats.
    def sweep(a,b):
        tested.append((a.copy(),b.copy()))
        if np.array_equal(a,start):
            ok=np.allclose(b[:3],[0,3,20])
        elif np.array_equal(b,goal):
            ok=np.allclose(a[:3],[6,0,23])
        else:
            ok=np.allclose(a[:3],[0,3,20]) and np.allclose(b[:3],[6,0,23])
        return SimpleNamespace(clear=bool(ok))
    route=affine_transit(p,start,goal,sweep)
    assert route is not None
    np.testing.assert_allclose(route[0][:3],[0,3,20],atol=1e-9)
    np.testing.assert_allclose(route[1][:3],[6,0,23],atol=1e-9)
    np.testing.assert_array_equal(route[-1],goal)
    prev=start
    for q in route:
        assert sweep(prev,q).clear
        assert np.all(q>=kin.minimum) and np.all(q<=kin.maximum)
        prev=q


def test_global_rrt_fallback_keeps_every_returned_edge_checked():
    class World:
        def sweep(self,a,b,*_,**kw):
            points=np.linspace(a,b,129)
            return SimpleNamespace(clear=not np.any((abs(points[:,0])<.4)&(abs(points[:,1])<.6)))
    kin=SimpleNamespace(minimum=np.array([-2.,-2.]),maximum=np.array([2.,2.]),rotary=np.array([False,False]))
    start=np.array([-1.,0.]);goal=np.array([1.,0.]);w=World()
    route=find_route(kin,w,start,goal,None,160,Audit())
    assert route is not None
    np.testing.assert_array_equal(route[-1],goal)
    prev=start
    for q in route:
        assert w.sweep(prev,q).clear
        prev=q
