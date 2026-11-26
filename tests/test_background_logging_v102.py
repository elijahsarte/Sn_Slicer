import json
import time
import numpy as np
import pytest
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings
from sn_slicer.snapshot import StateReader


def test_background_order_mutation_snapshot_and_callbacks(tmp_path):
    callbacks=[]
    a=Audit(Settings(record_state=True,log_level='DEBUG'),tmp_path,callback=callbacks.append,background=True)
    try:
        values=np.array([1.,-0.,float('nan')]); nested={'q':values,'point':[1,2,3]}
        for i in range(200):
            a.emit('instruction','motion',data={'index':i,'instruction':dict(nested)},visual={'instruction':dict(nested)})
            a.record_material(i,nested)
            values[0]+=1; nested['point'][0]+=1
        a.set_state('sample',nested);a.emit('resume_checkpoint','boundary')
        target=a.save_snapshot(tmp_path/'saved.snlog',{'view':1})
        r=StateReader(target)
        try:
            assert len(list(r.instructions()))==200
            assert r.event(2)['data']['instruction']['q'][0]==1.
            assert np.signbit(r.event(2)['data']['instruction']['q'][1])
            assert r.event(2)['data']['instruction']['q'][2]=='nan'
            assert r.state('motion')['point'][0]==200
            assert r.state('sample')['q'][0]==201
            assert r.state('interface')=={'view':1}
            assert r.db.execute('select count(*) from material').fetchone()==(200,)
        finally:r.close()
        assert len(callbacks)==202
    finally:a.close()
    assert a.state_log.logging_statistics()['written_events']==202
    assert a.state_log.closed
    assert not a.state_log._thread.is_alive()


def test_background_text_only_and_failure_file(tmp_path):
    a=Audit(Settings(record_state=False,log_level='DEBUG'),tmp_path,background=True)
    try:
        a.emit('sample','debug',data={'q':np.array([1.,2.])})
        try:raise ValueError('deliberate failure')
        except ValueError as exc:a.failure(exc)
    finally:a.close()
    records=[json.loads(l) for l in a.events_path.read_text().splitlines()]
    assert records[-2]['data']['q']==[1.,2.]
    assert records[-1]['stage']=='failure'
    assert json.loads((a.directory/'failure.json').read_text())['error']=='deliberate failure'


def test_background_writer_crash_detected_and_failure_retained(tmp_path,monkeypatch):
    a=Audit(Settings(),tmp_path,background=True)
    from sn_slicer.snapshot import StateLog
    a.state_log.flush()
    def fail(*args,**kwargs):raise OSError('simulated writer failure')
    monkeypatch.setattr(StateLog,'append',fail)
    a.emit('sample','trigger failure')
    a.state_log.publish()
    a.state_log._thread.join(5)
    deadline=time.monotonic()+5
    while not a.state_log.error and time.monotonic()<deadline:time.sleep(.01)
    try:
        with pytest.raises(PlanningError) as exc:a.emit('sample','test')
        assert exc.value.code=='LOG_STORAGE'
        a.failure(exc.value)
        assert a.in_memory_failure['code']=='LOG_STORAGE'
        assert (a.directory/'failure.json').exists()
    finally:
        with pytest.raises(OSError):a.close()
    assert a.state_log.closed


def test_background_display_does_not_forward_hidden_debug(tmp_path):
    events=[];a=Audit(Settings(),tmp_path,callback=events.append,background=True,callback_mode='display')
    try:
        a.emit('ik_iteration','hidden',level='DEBUG',math={'residual':[1]})
        a.emit('info','visible')
    finally:a.close()
    assert [e['stage'] for e in events]==['run','info']
    r=StateReader(a.state_path)
    try:assert r.event(2)['math']=={'residual':[1]}
    finally:r.close()


def test_seed_batch_preserves_order_context_and_diagnostics(tmp_path):
    from sn_slicer.audit import _context
    events=[]
    for i in range(130):
        math={'q':np.array([i*1.,-0.]),'residual':np.array([1.,2.,3.]),'iteration':i}
        events.append(('record_solver_evaluation',(math,),{}))
        events.append(('emit',('ik_iteration','Inverse kinematics residual'),{'level':'DEBUG','math':math}))
    events.append(('record_solver_result',({'q':np.array([1.,2.])},),{}))
    events.append(('emit',('ik_candidate','finished'),{'level':'DEBUG','data':{'q':[1.,2.]}}))
    outputs=[]
    for background in (False,True):
        a=Audit(Settings(log_level='DEBUG',log_math=True),tmp_path,background=background)
        token=_context.set({'chunk':'abc','layer':3,'chunk_frame':np.eye(4).tolist()})
        try:
            a.replay_seed_events(events)
            assert a.last['stage']=='ik_candidate'
            assert len(a._recent_solver)==40 and a._recent_solver[-1]['iteration']==129
            assert a._completed_solver_result['q']==[1.,2.]
        finally:_context.reset(token);a.close()
        r=StateReader(a.state_path)
        try:
            rows=[r.event(seq) for seq, in r.db.execute('select sequence from events where sequence>1 order by sequence')]
            for row in rows:
                for key in ('utc','elapsed','run_id'):row.pop(key)
            outputs.append(rows)
        finally:r.close()
    assert outputs[0]==outputs[1]
    assert len(outputs[1])==131


def test_background_large_numeric_arrays_and_key_types(tmp_path):
    a=Audit(Settings(),tmp_path,background=True)
    values=np.arange(200,dtype='>f8').reshape(20,10)[:,::2]
    original=values.copy(); a.emit('sample','values',math={'array':values,(1,2):'tuple key',42:'integer key','small':np.array([-0.,np.inf])})
    values[:]=-7
    a.close();r=StateReader(a.state_path)
    try:
        data=r.event(2)['math']
        assert np.array_equal(data['array'],original)
        assert data['array'].dtype==original.dtype
        assert data['(1, 2)']=='tuple key' and data['42']=='integer key'
        assert np.signbit(data['small'][0]) and data['small'][1]=='inf'
    finally:r.close()


def test_profile_drain_is_separate_from_planning_wall(tmp_path):
    from types import SimpleNamespace
    from sn_slicer.performance import profile_run
    a=Audit(Settings(),tmp_path,background=True)
    p=SimpleNamespace(audit=a,settings=a.settings,kinematics=None)
    @profile_run
    def run(planner):
        for i in range(100):a.emit('sample','sample',data={'i':i})
        return 1
    assert run(p)==1
    planned=(a.performance.finished_at-a.performance.started)/1e9
    a.close()
    report=json.loads((a.directory/'performance.json').read_text())
    assert report['wall_s']==planned and report['status']=='complete'
    assert report['logging_storage']['written_events']==101
    assert report['logging_storage']['final_drain_s']>=0
    assert report['logging_storage']['pending_batches']==0


def test_background_option_is_fixed_for_run_and_can_be_disabled(tmp_path):
    a=Audit(Settings(background_logging=False),tmp_path,background=True)
    try:assert a._background is None
    finally:a.close()


def test_failed_snapshot_destination_does_not_kill_writer(tmp_path):
    a=Audit(Settings(),tmp_path,background=True)
    try:
        a.emit('sample','before')
        with pytest.raises(OSError):a.save_snapshot(tmp_path/'missing'/'snapshot.snlog')
        a.emit('sample','after');a.save_snapshot(tmp_path/'valid.snlog')
    finally:a.close()
    r=StateReader(a.state_path)
    try:assert r.event(3)['message']=='after'
    finally:r.close()


def test_sidecar_failure_retains_authoritative_failure_record(tmp_path):
    a=Audit(Settings(),tmp_path,background=True)
    try:
        (a.directory/'failure.json').mkdir()
        a.failure(PlanningError('TEST','sidecar error'))
    finally:a.close()
    r=StateReader(a.state_path)
    try:
        assert r.state('result')['data']['code']=='TEST'
        assert 'logging_error' in r.state('result')['data']
    finally:r.close()


def test_display_failure_does_not_abort_authoritative_journal(tmp_path):
    def callback(event):raise OSError('display storage full')
    a=Audit(Settings(),tmp_path,callback=callback,background=True)
    try:
        a.state_log.flush()
        with pytest.raises(PlanningError) as err:a.checkpoint()
        assert err.value.code=='DISPLAY_STORAGE'
        a.failure(err.value)
    finally:a.close()
    r=StateReader(a.state_path)
    try:assert r.state('result')['data']['code']=='DISPLAY_STORAGE'
    finally:r.close()


def test_explicit_full_power_loss_policy_keeps_synchronous_commit(tmp_path,monkeypatch):
    monkeypatch.setenv('SN_SLICER_POWER_LOSS_PROTECTION','1')
    a=Audit(Settings(),tmp_path,background=True)
    try:assert a._background is None
    finally:a.close()


def test_backlog_is_bounded_and_all_events_are_written(tmp_path,monkeypatch):
    from sn_slicer import background_log as backend
    monkeypatch.setattr(backend,'BACKLOG_BYTES',8192)
    monkeypatch.setattr(backend,'BATCH_BYTES',2048)
    monkeypatch.setattr(backend,'MAX_BATCHES',2)
    a=Audit(Settings(),tmp_path,background=True)
    try:
        a.state_log.flush()
        # Exclude the single oversized startup metadata packet from this test.
        a.state_log._peak=0
        for i in range(300):a.emit('sample','bounded',data={'text':str(i)+'x'*1000})
    finally:a.close()
    stats=a.state_log.logging_statistics()
    assert stats['written_events']==301 and stats['pending_batches']==0
    assert stats['peak_queued_bytes_estimate']<=8192
    assert stats['backpressure_count']>0
