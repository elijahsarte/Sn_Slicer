from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from sn_slicer.audit import Cancelled, PlanningError
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.path_arrival import reversed_open_path, plan_with_arrival_recovery


def inputs(role='wall', **kwargs):
    source=np.array([[0.,0.,.4],[2.,0.,.4],[2.,1.,.4]])
    samples=np.insert(source,1,[1.,0.,.4],axis=0)
    points=samples*np.array([1.1, .9, 1.])
    normals=np.array([[0.,0.,1.],[0.,.1,.99],[.1,0.,.99],[.2,0.,.98]])
    return PathSegment(source, 4, role, .4, **kwargs), MappedPath(points,normals,np.array([1.,1.2,1.3,1.4]),samples,np.array([1.,.9,1.1,1.2]))


@pytest.mark.parametrize('role',['wall','solid','infill'])
@pytest.mark.parametrize('flow',[{}, {'widths':np.array([.1,.3])},{'extrusion':np.array([0.,.2,.6])}])
def test_reversal_preserves_geometry_attributes_and_integrated_flow(role,flow):
    path,mapped=inputs(role,**flow)
    rev,values=reversed_open_path(path,mapped)
    for name in ['points','normals','source_points','volume_scales','thickness_scales']:
        np.testing.assert_array_equal(getattr(values,name),getattr(mapped,name)[::-1])
    np.testing.assert_array_equal(rev.points,path.points[::-1])
    def volume(p,m):
        lengths=np.linalg.norm(np.diff(p.points,axis=0),axis=1)
        s=np.r_[0,np.cumsum(lengths)]
        t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(m.source_points,axis=0),axis=1))]
        edge=(p.extrusion[1:] if p.extrusion is not None else lengths*(p.widths if p.widths is not None else .45))
        return np.diff(np.interp(t,s,np.r_[0,np.cumsum(edge)]))*(m.volume_scales[1:]+m.volume_scales[:-1])/2
    np.testing.assert_allclose(volume(path,mapped),volume(rev,values)[::-1],rtol=1e-13,atol=1e-14)
    roundtrip=reversed_open_path(rev,values)
    for name in ['points','widths','extrusion']:
        np.testing.assert_array_equal(getattr(roundtrip[0],name),getattr(path,name))
    for name in ['points','normals','source_points','volume_scales','thickness_scales']:
        np.testing.assert_array_equal(getattr(roundtrip[1],name),getattr(mapped,name))


@pytest.mark.parametrize('case',['external','front','arc','closed','duplicate','unmatched','degenerate_mapped','bad_widths'])
def test_directional_or_uncertified_paths_not_reversed(case):
    p,m=inputs()
    if case=='external':p=replace(p,role='external')
    elif case=='front':p=replace(p,front=(1.,0.))
    elif case=='arc':p=replace(p,arc={'direction':1})
    elif case=='closed':p=replace(p,points=np.r_[p.points,p.points[:1]])
    elif case=='duplicate':p=replace(p,points=np.insert(p.points,1,p.points[0],axis=0))
    elif case=='unmatched':m=replace(m,source_points=m.source_points+1)
    elif case=='degenerate_mapped':m.points[1]=m.points[0]
    elif case=='bad_widths':p=replace(p,widths=np.array([.1]))
    assert reversed_open_path(p,m) is None


class Probe:
    def __init__(self, original=None, alternate=None, *, commit_first=False, commit_alternate=False):
        self.plan=SimpleNamespace(instructions=[])
        self.settings=SimpleNamespace(arrival_time_limit=60.,instruction_shortcut_version=6)
        self.events=[];self.calls=[]
        self.audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda stage,*a,**kw:self.events.append(stage))
        self.errors=(original,alternate);self.commit=(commit_first,commit_alternate)
    def _plan_path_impl(self,chunk,path,mapped,area,index,*,arrival_limit=None):
        i=len(self.calls); self.calls.append((path,mapped,arrival_limit))
        if self.commit[i]:self.plan.instructions.append(object())
        if self.errors[i] is not None:raise self.errors[i]
        return True


def fail(code='NO_ARRIVAL_ROUTE'):
    return PlanningError(code,code)


def run(probe,p=None,m=None):
    if p is None:p,m=inputs()
    return plan_with_arrival_recovery(probe,None,p,m,1.,5)


def test_opposite_endpoint_gets_full_budget_and_normal_planner():
    p,m=inputs(widths=np.array([.2,.3])); probe=Probe(fail())
    assert run(probe,p,m)
    assert len(probe.calls)==2
    assert probe.calls[0][2] is None and probe.calls[1][2]==60.
    np.testing.assert_array_equal(probe.calls[1][0].points,p.points[::-1])
    np.testing.assert_array_equal(probe.calls[1][1].normals,m.normals[::-1])
    assert probe.events==['arrival_reverse_candidate','arrival_reverse_recovered']


def test_successful_original_never_reversed():
    probe=Probe(); assert run(probe); assert len(probe.calls)==1; assert not probe.events


def test_open_wall_first_edge_timeout_recovers_from_opposite_endpoint():
    p,m=inputs(widths=np.array([.2,.3]));probe=Probe(fail('SEGMENT_TIME_LIMIT'))
    assert run(probe,p,m)
    assert len(probe.calls)==2
    assert probe.calls[0][2] is None and probe.calls[1][2]==60.
    np.testing.assert_array_equal(probe.calls[1][0].points,p.points[::-1])
    assert probe.events==['arrival_reverse_candidate','arrival_reverse_recovered']


def test_open_wall_timeout_after_extrusion_is_not_retried():
    p,m=inputs();probe=Probe(fail('SEGMENT_TIME_LIMIT'),commit_first=True)
    with pytest.raises(PlanningError) as info:run(probe,p,m)
    assert info.value.code=='SEGMENT_TIME_LIMIT' and len(probe.calls)==1
    assert 'arrival_reverse_candidate' not in probe.events


@pytest.mark.parametrize('error',[fail(),fail('BUILD_DIRECTION_UNREACHABLE'),fail('SEGMENT_TIME_LIMIT')])
def test_uncommitted_reverse_failure_preserves_original_error(error):
    original=fail();probe=Probe(original,error)
    with pytest.raises(PlanningError) as info:run(probe)
    assert info.value is original and len(probe.calls)==2
    assert 'arrival_reverse_recovered' not in probe.events


@pytest.mark.parametrize('original,alternate,commit_first,commit_alternate,expected',[
    (fail(),None,True,False,1), (fail('UNSUPPORTED_DEPOSITION'),None,False,False,1),
    (fail(),fail(),False,True,2),(fail(),fail('UNSUPPORTED_DEPOSITION'),False,False,2),
    (fail(),Cancelled(),False,False,2),(Cancelled(),None,False,False,1)])
def test_no_retry_after_commit_or_nonarrival_error(original,alternate,commit_first,commit_alternate,expected):
    probe=Probe(original,alternate,commit_first=commit_first,commit_alternate=commit_alternate)
    with pytest.raises(PlanningError) as info:run(probe)
    assert info.value is (original if expected==1 else alternate)
    assert len(probe.calls)==expected


def test_existing_closed_wall_seam_recovery_retained():
    points=np.array([[0.,0.,.4],[1.,0.,.4],[1.,1.,.4],[0.,1.,.4],[0.,0.,.4]])
    p=PathSegment(points,0,'wall',.4);m=MappedPath(points,np.tile([0.,0.,1.],(5,1)),np.ones(5),points)
    probe=Probe(fail()); assert run(probe,p,m)
    np.testing.assert_array_equal(probe.calls[1][0].points[0],points[2])
    assert probe.calls[1][2]==12.
    assert probe.events==['arrival_seam_candidate','arrival_seam_recovered']


def test_real_planner_uses_checked_arrival_and_deposits_reversed_wall(tmp_path,monkeypatch):
    # Exercise the production planner when optional geometry libraries are installed.
    pytest.importorskip('manifold3d')
    pytest.importorskip('rtree')
    import trimesh
    from sn_slicer.audit import Audit
    from sn_slicer.chunks import Chunk
    from sn_slicer.config import Settings,default_machine
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    mesh=trimesh.creation.box([4,4,1]);mesh.apply_translation([0,0,.5])
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        planner=Planner(Document(mesh,'test','test',np.zeros(3)),default_machine(),settings,audit)
        chunk=Chunk('chunk-001',mesh,np.eye(4))
        area=np.pi*(planner.machine.filament_diameter/2)**2
        points=np.array([[0.,0.,.4],[1.,0.,.4],[2.,0.,.4]])
        path=PathSegment(points,0,'wall',.4,widths=np.array([.2,.3]))
        mapped=MappedPath(points,np.tile([0.,0.,1.],(3,1)),np.ones(3),points)
        travel=planner.travel_to
        attempted=[]
        def first_blocked(point,*args,**kwargs):
            attempted.append(np.asarray(point).copy())
            if len(attempted)==1:raise PlanningError('NO_ARRIVAL_ROUTE','Injected original arrival failure')
            return travel(point,*args,**kwargs)
        monkeypatch.setattr(planner,'travel_to',first_blocked)
        assert planner._plan_path(chunk,path,mapped,area,0)
        np.testing.assert_allclose(attempted[:2],points[[0,-1]])
        extrusion=[i for i in planner.plan.instructions if i.kind=='extrude']
        assert extrusion
        np.testing.assert_allclose(extrusion[-1].point,points[0],atol=settings.position_tolerance)
        assert sum(i.extrusion for i in extrusion)==pytest.approx(.4*(.2+.3)/area,rel=1e-6)
    finally:audit.close()
