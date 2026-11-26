import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pytest
from sn_slicer.audit import Audit, json_value
from sn_slicer.config import Settings
from sn_slicer.snapshot import StateLog, StateReader, compact_log, BLOCK_BYTES


def event(i,stage='ik_iteration',**body):
    return dict(schema=1,run_id='test',sequence=i,elapsed=i*.01,utc='2026-11-25T00:00:00.123456+00:00',stage=stage,level='DEBUG',message=stage,context={'chunk':'one','frame':np.eye(4).tolist()},**body)


def test_native_records_match_legacy_and_snapshot_mutation(tmp_path):
    p=tmp_path/'native.snlog'; w=StateLog(p)
    a=np.arange(72,dtype=np.float64).reshape(8,9); a[0,0]=-0.
    v=np.array([np.nan,-0.,np.inf]); payload={'v':v,'alias':v,'large':a,'nested':[{1:'old','1':'new'},Path('test'),np.int64(3)],'tuple':(1,2)}
    legacy=w.codec.unpack(w.pack(payload,compress=False))
    native=w.codec.unpack(w._native_record(payload))
    assert legacy==native
    w.append(event(1,math=payload)); v[:]=5; a[:]=2
    w.close(); r=StateReader(p)
    try:
        data=r.event(1)['math']; assert data['v'][0]=='nan' and np.signbit(data['v'][1]); assert data['alias']==data['v']; assert data['large'][0,1]==1
        assert r.db.execute('pragma integrity_check').fetchone()==('ok',)
    finally:r.close()


def test_pending_motion_and_boundary_material_are_committed(tmp_path):
    p=tmp_path/'motion.snlog'; w=StateLog(p)
    for i in range(1,17):
        command={'point':[i,0,0],'kind':'extrude','joints':[0,1,2]}
        w.append(event(i,'instruction',data={'index':i-1,'instruction':command},visual={'instruction':command}))
        w.material(i-1,{'point':command['point']},i)
        command['point'][0]=-100
    w.append(event(17,'resume_checkpoint',data={'count':16}))
    r=StateReader(p)
    try:
        assert r.state('motion')['point']==[16,0,0]
        assert len(list(r.instructions()))==16
        assert r.db.execute('select count(*) from material').fetchone()==(16,)
        assert r.event(16)['visual']['instruction']['point']==[16,0,0]
    finally:r.close(); w.close()


def test_native_and_old_dictionary_records_mix_and_compact(tmp_path):
    p=tmp_path/'mix.snlog'; w=StateLog(p,compact_records=True)
    w.append(event(1,data={'q':[1.,2.]}));w.close()
    w=StateLog(p,existing=True);w.append(event(2,data={'q':[3.,4.]}));w.close()
    q=compact_log(p,tmp_path/'compact.snlog');r=StateReader(q)
    try: assert r.event(1)==event(1,data={'q':[1.,2.]}) and r.event(2)==event(2,data={'q':[3.,4.]})
    finally:r.close()


def test_block_size_bound_and_snapshot(tmp_path):
    p=tmp_path/'large.snlog'; w=StateLog(p)
    big='x'*(BLOCK_BYTES//2)
    for i in range(1,5):
        w.append(event(i,data={'text':big})); assert w._pending_block_bytes<=BLOCK_BYTES
    target=w.save(tmp_path/'copy.snlog'); w.close();r=StateReader(target)
    try:assert [len(r.event(i)['data']['text']) for i in range(1,5)]==[len(big)]*4
    finally:r.close()


def test_text_boundary_flush_and_state_disabled_immediate(tmp_path):
    for state in (True,False):
        a=Audit(Settings(record_state=state),tmp_path)
        a.emit('progress','ordinary',data={'q':[1,2]})
        if not state:assert 'ordinary' in a.events_path.read_text()
        a.emit('resume_checkpoint','boundary');a.emit('warning','error',level='WARNING')
        text=[json.loads(line) for line in a.events_path.read_text().splitlines()]
        assert [e['stage'] for e in text][-3:]==['progress','resume_checkpoint','warning']
        a.close()


def test_context_cache_preserves_mutation_signed_zero_and_native_type(tmp_path):
    w=StateLog(tmp_path/'ctx.snlog');c={'point':[0.,1.]}
    for i,v in enumerate([0.,-0.,0,1.,np.float64(3.)],1):
        c['point'][0]=v;e=event(i);e['context']=c;w.append(e)
    w.close();r=StateReader(w.path)
    try:
        a=[r.event(i)['context']['point'][0] for i in range(1,6)]
        assert np.signbit(a[1]) and not np.signbit(a[0]); assert type(a[2]) is int and a[-1]==3.
    finally:r.close()


def test_binary_display_spool_interleaves_reads_writes_and_large_records():
    from sn_slicer.event_io import BufferedEventFile
    f=BufferedEventFile();refs=[];values=[]
    try:
        for i in range(700):
            e={'sequence':i,'point':[i*.01,-0.,2.],'payload':'abc'*(100000 if i==390 else 50)}
            refs.append(f.append(e));values.append(e)
            if i%13==0:
                assert f.read(*refs[i//2])==values[i//2]
        for i in (699,0,390,250):
            e=f.read(*refs[i]);assert e==values[i] and np.signbit(e['point'][1])
    finally:f.close()
    assert f.file.closed


def test_async_blocks_are_ordered_and_drained_at_recovery_boundary(tmp_path):
    w=StateLog(tmp_path/'async.snlog')
    for i in range(1,257):w.append(event(i,data={'text':str(i)*300}))
    assert w._compression_job is not None
    w.append(event(257,'resume_checkpoint'))
    assert w._compression_job is None
    stats=w.logging_statistics();assert stats['async_blocks']>=1 and stats['pending_events']==0 and stats['uncompressed_bytes']>stats['compressed_bytes']
    r=StateReader(w.path)
    try:assert [r.event(i)['data']['text'] for i in (1,128,256)]==[str(i)*300 for i in (1,128,256)]
    finally:r.close()
    for i in range(258,514):w.append(event(i,data={'text':str(i)*300}))
    assert w._compression_job is not None
    w.abort(); assert w.closed and w._compression_executor is None
    r=StateReader(w.path)
    try:assert r.db.execute('select max(sequence) from events').fetchone()==(257,)
    finally:r.close()


def test_compression_worker_storage_error_is_reported(tmp_path,monkeypatch):
    import threading
    from sn_slicer import snapshot
    from sn_slicer.audit import PlanningError
    real=snapshot.zlib.compress
    def fail_worker(data,level):
        if threading.current_thread().name.startswith('snlog-compress'):raise OSError('simulated compression storage failure')
        return real(data,level)
    a=Audit(Settings(),tmp_path);monkeypatch.setattr(snapshot.zlib,'compress',fail_worker)
    try:
        for i in range(256):a.emit('sample','sample',level='DEBUG',data={'text':str(i)*300})
        with pytest.raises(PlanningError) as error:a.emit('resume_checkpoint','boundary')
        assert error.value.code=='LOG_STORAGE' and a.state_log.closed
    finally:a.close()
