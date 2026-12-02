"""Geometry-independent source-edge transaction invariants (no native renderer)."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS
from collections import OrderedDict
import time
import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.deposition_recovery import EdgeTrial, OverlayIndex, TrialAudit, seam_overlap


class Index:
    def __init__(self): self.boxes=[]
    def insert(self,i,b):
        assert i==len(self.boxes);self.boxes.append(tuple(b))
    def intersection(self,b):
        b=np.asarray(b)
        return iter(i for i,x in enumerate(self.boxes) if np.all((np.asarray(x[:3])<=b[3:])&(np.asarray(x[3:])>=b[:3])))
    def close(self): raise AssertionError('live index must not be closed')


class Audit:
    def __init__(self):self.events=[];self._deadline=None;self.settings=NS(record_state=False)
    def checkpoint(self):pass
    def transaction(self):return nullcontext()
    def emit(self,*a,**k):self.events.append(('emit',a,k))
    def set_state(self,*a,**k):self.events.append(('state',a,k))
    def record_material(self,*a,**k):self.events.append(('material',a,k))
    @contextmanager
    def deadline(self,seconds,**k):
        old=self._deadline;self._deadline=time.monotonic()+seconds
        try:yield
        finally:self._deadline=old


def bead(x,axes=None):return (np.array([x,0.,0.]),np.eye(3) if axes is None else axes,np.array([.1,.2,.1]))


def owner():
    a=Audit();i=Index();i.insert(0,(-.3,-.2,-.1,.3,.2,.1))
    m=NS(beads=[bead(0.)],index=i,planar_layers={},_geometry_cache={})
    w=NS(centers=[np.zeros(3)],radii=[.3],_index_blocks={},_block_extrema={},material_bounds=np.array([[-.3]*3,[.3]*3]),
         _sweep_clear=OrderedDict(),_sweep_occupancy=None,audit=a,material_geometry=m,_indexed=0,
         index_build_points=0,_deposit_index=1,maximum_bead_radius=.3,material_geometry_sphere_count=1)
    p=NS(plan=NS(instructions=['old'],stats={'nested':{'value':1}}),audit=a,world=w,support=m,
         _path_beads=[[0,.2,.4]],_parallel_contours=[8],_parallel_bead_records=[[0,.2,.4]],
         q=np.zeros(3),current_point=np.zeros(3),_fallback_reported=set(),_quality_reported=set())
    p._path_support=NS(beads=m.beads,index=m.index,_bead_limit=1)
    return p


def add_trial(trial):
    t=trial.planner
    t.support.index.insert(1,(.1,-.2,-.1,.7,.2,.1));t.support.beads.append(bead(.4))
    t.world.centers.append(np.array([.4,0.,0.]));t.world.radii.append(.3)
    t.world.material_geometry_sphere_count=2;t.world._deposit_index=2
    t.plan.instructions.append('new');t.plan.stats['nested']['value']=2;t._path_beads.append([1,.2,.4])
    t._parallel_contours.append(8);t._parallel_bead_records.append([1,.2,.4]);t.q[0]=.4
    t.audit.emit('instruction','private instruction',data={'index':1})
    t.audit.record_material(1,{'center':t.world.centers[-1]})
    t.audit.set_state('planner',{'q':t.q})


def test_private_trial_does_not_mutate_prefix_even_after_partial_deposition():
    p=owner();trial=EdgeTrial(p);add_trial(trial)
    assert p.plan.instructions==['old'] and len(p.world.centers)==len(p.support.beads)==1
    assert p.plan.stats['nested']['value']==1 and p.q[0]==0 and not p.audit.events
    assert len(p.support.index.boxes)==1 and p._path_support._bead_limit==1
    trial.planner.audit.reject(PlanningError('NO_DEPOSITION_ROUTE','blocked second piece'))
    assert [x[1][0] for x in p.audit.events]==['edge_recovery_trial_rejected']


def test_commit_preserves_live_index_and_prefix_and_publishes_in_order():
    p=owner();centers,beads,index=p.world.centers,p.support.beads,p.support.index
    trial=EdgeTrial(p);add_trial(trial);trial.commit()
    assert p.world.centers is centers and p.support.beads is beads and p.support.index is index
    assert p._path_support.beads is beads and p._path_support.index is index and p._path_support._bead_limit==1
    assert p.plan.instructions==['old','new'] and p.plan.stats['nested']['value']==2
    assert len(centers)==len(beads)==len(index.boxes)==2 and p.world.material_geometry is p.support
    assert p._path_beads[-1][0]==1 and p._parallel_contours==[8,8]
    assert [x[0] for x in p.audit.events]==['emit','material','state']
    assert p.q[0]==.4 and p.world.material_geometry_sphere_count==2


def test_overlay_index_matches_inclusive_queries_without_mutating_base():
    i=Index();i.insert(0,(0,0,0,1,1,1));overlay=OverlayIndex(i,1)
    overlay.insert(1,(1,1,1,2,2,2));overlay.insert(2,(3,3,3,4,4,4))
    assert list(overlay.intersection((1,1,1,1,1,1)))==[0,1]
    assert list(overlay.intersection((2.1,2.1,2.1,3,3,3)))==[2]
    assert list(i.intersection((0,0,0,4,4,4)))==[0];overlay.close()
    with pytest.raises(ValueError):overlay.insert(4,(0,0,0,1,1,1))


def test_inscribed_endpoint_overlap_is_positive_volume_not_tip_distance_only():
    assert seam_overlap(bead(0),bead(.3))
    assert not seam_overlap(bead(0),bead(.41))
    assert not seam_overlap(bead(0),bead(.4)) # zero volume contact
    a=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    assert seam_overlap(bead(0),bead(.15,a))


def test_trial_deadline_cannot_extend_parent_budget():
    a=Audit();t=TrialAudit(a)
    with a.deadline(.5):
        end=a._deadline
        with t.deadline(30):assert a._deadline<=end+1e-5
        assert a._deadline==end


def test_buffer_snapshots_mutable_solver_state():
    p=owner();t=TrialAudit(p.audit);q=np.zeros(2)
    t.set_state('planner',{'q':q});q[:]=5
    t.publish();assert np.array_equal(p.audit.events[0][1][1]['q'],[0,0])


def test_failed_trial_full_state_is_diagnostic_not_executable_instruction():
    p=owner();p.audit.settings.record_state=True
    t=EdgeTrial(p);add_trial(t);t.planner.audit.reject(PlanningError('SEGMENT_TIME_LIMIT','private timeout'))
    assert [x[1][0] for x in p.audit.events]==['edge_recovery_trial_rejected','edge_recovery_trial_events']
    assert p.plan.instructions==['old'] and len(p.support.beads)==1
    records=p.audit.events[-1][2]['data']['records']
    assert [x[0] for x in records]==['emit','record_material','set_state']


def test_commit_rejects_mutated_prefix():
    p=owner();t=EdgeTrial(p);add_trial(t);p.plan.instructions.append('new owner command')
    with pytest.raises(RuntimeError,match='Live material changed'):t.commit()
    assert len(p.world.centers)==len(p.support.beads)==1 and not p.audit.events
