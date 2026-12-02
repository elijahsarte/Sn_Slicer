"""A failed virtual suffix is distinct from an explicitly selected instruction."""
from types import SimpleNamespace as NS
import json, zipfile, io
import numpy as np
import pytest
from sn_slicer.recovery import SavedSlice
from sn_slicer.config import Settings, default_machine
from sn_slicer import export


def saved(tmp_path):
    commands=[NS(kind='extrude',chunk='branch',layer=2,role='wall') for _ in range(4)]
    page=dict(sphere_start=0,bead_start=0,centers=[[0,0,0]],radii=[.3],bead_centers=[[0,0,0]],bead_axes=[np.eye(3).tolist()],bead_halves=[[.1,.2,.1]],complete_geometry=True)
    cp=dict(instructions=3,edge_position=1,path_state_id='path',chunk='branch',contour=9,beads=[[i,.4,.45] for i in range(3)],material_page=page)
    st=dict(id='path',ends=[1,4,7],layer=2,role='wall')
    failure={'stage':'failure','data':{'code':'SEGMENT_TIME_LIMIT','context':{'chunk':'branch','contour':9,'layer':2,'point':4,'instruction':3}}}
    return SavedSlice(tmp_path/'original.snreplay',None,None,None,commands,[cp],{},path_states={'path':st},terminal_result=failure)


def test_default_failed_edge_retry_preserves_atomic_prefix(tmp_path):
    job=saved(tmp_path);exact=job.at();repair=job.retry()
    assert exact.verification_prefix==job.instructions and len(exact.instructions)==3
    assert repair.instructions==job.instructions[:3] and repair.verification_prefix is None
    assert repair.discarded_failed_suffix==1 and repair.failure_code=='SEGMENT_TIME_LIMIT'
    assert repair.material_pages==exact.material_pages
    assert len(job.instructions)==4 and job.at().verification_prefix==job.instructions
    assert job.at(2).verification_prefix==job.instructions[:2]


@pytest.mark.parametrize('change',['other_contour','other_source_edge','other_instruction','other_layer','completed','cancelled','no_material','other_chunk_suffix','other_role_suffix','no_path_state'])
def test_do_not_rewind_unproven_or_nonfailure_suffix(tmp_path,change):
    job=saved(tmp_path);context=job.terminal_result['data']['context']
    if change=='other_contour':context['contour']=8
    elif change=='other_source_edge':context['point']=7
    elif change=='other_instruction':context['instruction']=2
    elif change=='other_layer':context['layer']=3
    elif change=='completed':job.terminal_result['stage']='complete'
    elif change=='cancelled':job.terminal_result['data']['code']='CANCELLED'
    elif change=='no_material':job.checkpoints[0]['material_page']['complete_geometry']=False
    elif change=='other_chunk_suffix':job.instructions[-1].chunk='other'
    elif change=='other_role_suffix':job.instructions[-1].role='infill'
    elif change=='no_path_state':job.path_states={}
    assert job.failed_edge_retry() is None
    assert job.retry().verification_prefix==job.instructions


def replay(path, extra=1000):
    manifest={'schema':1,'machine':default_machine().model_dump(),'settings':Settings().model_dump(),'source':'fixture','source_sha256':'0'*64,'complete':False}
    model=io.BytesIO();np.savez(model,vertices=[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],faces=np.array([[0,1,2]]))
    def event(stage,data):return dict(schema=1,stage=stage,message=stage,elapsed=0.,data=data)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(manifest));z.writestr('model.npz',model.getvalue())
        z.writestr('events.jsonl','\n'.join(json.dumps(e) for e in [event('run',{}),event('collision',{'payload':'x'*extra}),event('failure',{'code':'SEGMENT_TIME_LIMIT'})]))


def test_large_recovery_stream_preserves_viewer_limit_and_filters_nonrecovery(tmp_path,monkeypatch):
    path=tmp_path/'large.snreplay';replay(path,30000)
    with zipfile.ZipFile(path) as z:other=sum(i.file_size for i in z.infolist() if i.filename!='events.jsonl')
    monkeypatch.setattr(export,'REPLAY_OTHER_BYTES',other+10)
    monkeypatch.setattr(export,'RECOVERY_EVENT_BYTES',40000)
    with pytest.raises(ValueError,match='512 MiB'):export.load_replay(path)
    events=[];meta,machine,settings,mesh,retained=export.load_replay(path,event_sink=events.append,recovery_only=True)
    assert [e['stage'] for e in events]==['run','failure'] and retained==[]
    with pytest.raises(ValueError,match='streaming event sink'):export.load_replay(path,recovery_only=True)
    monkeypatch.setattr(export,'RECOVERY_EVENT_BYTES',1000)
    with pytest.raises(ValueError,match='bounded uncompressed'):export.load_replay(path,event_sink=events.append,recovery_only=True)


def test_recovery_still_enforces_per_event_byte_limit(tmp_path,monkeypatch):
    path=tmp_path/'large.snreplay';replay(path,1000)
    monkeypatch.setattr(export,'REPLAY_LINE_BYTES',512)
    with pytest.raises(ValueError,match='event exceeds'):export.load_replay(path,event_sink=lambda e:None,recovery_only=True)


def test_recovery_compacts_exact_pages_without_dropping_material(tmp_path):
    from sn_slicer.resume_index import decode_pages
    job=saved(tmp_path)
    cp=job.checkpoints[0];last=cp['material_page']
    first={**last}
    cp['material_page']={**last,'sphere_start':1,'bead_start':1,'centers':[[1.,0.,0.]],'bead_centers':[[1.,0.,0.]]}
    job.checkpoints.insert(0,dict(instructions=1,beads=[[0,.4,.45]],material_page=first))
    exact=job.at();repair=job.retry()
    assert len(exact.material_pages)==2 and len(repair.material_pages)==1
    assert all(np.array_equal(a,b) for a,b in zip(decode_pages(exact.material_pages),decode_pages(repair.material_pages)))


def test_heading_order_retains_parent_guided_alternative():
    from sn_slicer.deposition_recovery import recovery_policies
    chunk=NS(substrate=object());planner=NS(_active_chunk=chunk)
    assert recovery_policies(planner)==[('blocked_pieces',True),('blocked_pieces_guided',False),('ordinary',False),('all_pieces',True)]
    assert planner._active_chunk is chunk and chunk.substrate is not None
    assert recovery_policies(NS())==[('blocked_pieces',True),('ordinary',False),('all_pieces',True)]
