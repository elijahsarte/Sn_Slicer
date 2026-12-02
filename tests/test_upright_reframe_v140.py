from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
import numpy as np
import pytest
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.upright_reframe import upright_equivalents
from sn_slicer.math3d import angle,transform_points
from sn_slicer.deposition_recovery import try_upright_segment


def test_reframe_arbitrary_relative_orientation_and_retain_normal_degradation():
    k=Kinematics(Machine.model_validate_json((Path(__file__).parent/'fixtures/recorded_eight_axis_machine_v23.json').read_text()))
    q=k.home.copy();q[3:]=[60,12,22,15,-8];old=k.forward(q)
    p=transform_points(np.linalg.inv(old.frames[k.machine.bed]),old.tip)
    n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.]);s=Settings();a=NS(checkpoint=lambda:None)
    cs=list(upright_equivalents(k,p,old,n,t,q,s,a));assert cs
    for c in cs:
        np.testing.assert_allclose(np.linalg.inv(c.pose.frames[k.machine.bed])@c.pose.frames[k.machine.tool],np.linalg.inv(old.frames[k.machine.bed])@old.frames[k.machine.tool],atol=5e-8,rtol=0)
        assert abs(c.orientation_error-angle(old.up,old.frames[k.machine.bed][:3,:3]@n))<1e-5
    assert not list(upright_equivalents(k,p,cs[0].pose,n,t,cs[0].pose.q,s,a))


def test_failed_upright_probe_does_not_modify_accepted_state(monkeypatch):
    import sn_slicer.deposition_recovery as r
    import sn_slicer.upright_reframe as u
    q=np.array([1.]);start=np.zeros(3);end=np.array([.1,0.,0.]);n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.]);
    pose=NS(up=np.array([0.,1.,0.]));a=NS(optional_search_deadline=lambda *a:nullcontext(),checkpoint=lambda:None)
    p=NS(q=q.copy(),current_point=start.copy(),kinematics=NS(forward=lambda q:pose),settings=Settings(),audit=a,_field_active=True,_path_beads=[1],_actual_point=lambda:start,_target_start_normal=n,_context={'chunk':'x','layer':2},_path_index=3)
    monkeypatch.setattr(r,'_eligible',lambda *a:True)
    calls=[]
    def proposals(*a,**k):calls.append(1);return iter(())
    monkeypatch.setattr(u,'upright_equivalents',proposals)
    assert not try_upright_segment(p,end,n,t,False,.01,0)
    assert not try_upright_segment(p,end,n,t,False,.01,0)
    assert calls==[1]
    np.testing.assert_array_equal(p.q,q);np.testing.assert_array_equal(p.current_point,start)

@pytest.mark.parametrize('overlap,expected',[(True,True),(False,False)])
def test_probe_commits_only_after_checked_deposition_and_overlap(monkeypatch,overlap,expected):
    import sn_slicer.deposition_recovery as r
    import sn_slicer.upright_reframe as u
    from sn_slicer.routing import ArrivalSearch
    start=np.zeros(3);end=np.array([.1,0.,0.]);n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.]);q=np.array([1.]);upright=np.array([0.])
    kin=NS(forward=lambda q:NS(up=n if q[0]==0 else np.array([0.,1.,0.])))
    class Audit:
        def optional_search_deadline(self,*a):return nullcontext()
        def checkpoint(self):pass
        def emit(self,*a,**k):pass
    world=NS(check_pose=lambda *a:NS(clear=True),travel_contact=lambda *a:None)
    p=NS(q=q.copy(),current_point=start.copy(),kinematics=kin,settings=Settings(),audit=Audit(),_field_active=True,_path_beads=[1],_actual_point=lambda:start,_target_start_normal=n,_context={'chunk':'x','layer':2},_path_index=3,world=world,plan=NS(stats={}))
    c=NS(pose=NS(q=upright));monkeypatch.setattr(r,'_eligible',lambda *a:True)
    monkeypatch.setattr(u,'upright_equivalents',lambda *a,**k:iter([c]));monkeypatch.setattr(r,'seam_overlap',lambda *a:overlap)
    monkeypatch.setattr(ArrivalSearch,'quick',lambda *a:[upright])
    committed=[]
    class Trial:
        b=1;n=0
        def __init__(self,p):
            self.planner=NS(q=q.copy(),settings=p.settings,current_point=start.copy(),support=NS(beads=[1]),plan=NS(instructions=[]),audit=p.audit,_actual_point=lambda:start)
            def arrive(*a):self.planner.plan.instructions.append(NS(kind='travel',joints=upright));self.planner.q=upright
            def extrude(*a):self.planner.plan.instructions.append(NS(kind='extrude',joints=upright));self.planner.support.beads.append(2);self.planner.current_point=end.copy()
            self.planner._commit_arrival=arrive;self.planner.print_segment=extrude
        def commit(self):committed.append(1);p.q=upright.copy();p.current_point=end.copy()
    monkeypatch.setattr(r,'EdgeTrial',Trial)
    assert try_upright_segment(p,end,n,t,False,.01,0)==expected
    assert bool(committed)==expected
    np.testing.assert_array_equal(p.current_point,end if expected else start)
