"""Ordered, bounded, low-priority background journal for interactive/headless runs.

The planner owns its instructions. A dedicated thread in the same process owns SQLite, journal encoding and
disk I/O. Only detached snapshots cross the in-memory queue.
"""
from __future__ import annotations

import os
import sys
import queue
import threading
import time
import traceback
from pathlib import Path

import numpy as np

BATCH_BYTES = 512 * 1024
BACKLOG_BYTES = 32 * 1024 * 1024
BATCH_COUNT = 256
MAX_BATCHES = 4096  # independent metadata bound; bytes remain the primary limit
BATCH_METADATA_BYTES = 256


import msgpack
import pickle


def _wire_default(value):
    if isinstance(value,np.ndarray):
        if value.size<64 and value.dtype.kind in 'biuf' and value.dtype.itemsize<=8:
            return value.tolist()
        if value.dtype.kind in 'biuf' and value.dtype.itemsize<=8:
            return msgpack.ExtType(42,msgpack.packb((value.dtype.str,value.shape,value.tobytes(order='C')),use_bin_type=True))
        raise TypeError('unusual array dtype')
    if isinstance(value,np.generic):
        item=value.item()
        if type(item) is type(value):raise TypeError('unusual scalar')
        return item
    if isinstance(value,Path):return str(value)
    raise TypeError('unusual audit value')


def _wire_ext(code, payload):
    if code!=42:return msgpack.ExtType(code,payload)
    dtype,shape,raw=msgpack.unpackb(payload,raw=False)
    return np.frombuffer(raw,dtype=np.dtype(dtype)).reshape(shape)


def _wire_pairs(pairs):
    # MessagePack maps permit tuple keys (encoded as arrays); preserve their
    # original Python key identity for the authoritative string-key codec.
    def key_value(key):
        return tuple(map(key_value,key)) if isinstance(key,list) else key
    return {key_value(k):v for k,v in pairs}


def decode_packet(packet):
    if packet[:1]==b'M':
        payload=memoryview(packet)[1:]
        try:return msgpack.unpackb(payload,raw=False,strict_map_key=False,ext_hook=_wire_ext)
        except TypeError:return msgpack.unpackb(payload,raw=False,strict_map_key=False,ext_hook=_wire_ext,object_pairs_hook=_wire_pairs)
    # Only locally generated in-memory packets use pickle for uncommon Python
    # values. Nothing from disk or an external source is unpickled.
    return pickle.loads(packet[1:])


def expand_packet(packet):
    op=decode_packet(packet)
    if op[0]=='solver_batch':
        _,header,flags,entries=op
        for sequence,elapsed,utc,values in entries:
            yield ('event',{**header,'sequence':sequence,'elapsed':elapsed,'utc':utc,'math':values},flags)
    else:yield op


def last_event(packet):
    op=decode_packet(packet)
    if op[0]=='solver_batch':
        _,header,flags,entries=op
        sequence,elapsed,utc,values=entries[-1]
        raw={**header,'sequence':sequence,'elapsed':elapsed,'utc':utc,'math':values}
    else:_,raw,flags=op
    return project_event(raw,flags[2],flags[3])


def project_event(raw, use_math, use_visual):
    from .audit import json_value
    projected = dict(raw)
    for key in ('data','math','visual'):projected.pop(key,None)
    if 'data' in raw: projected['data'] = json_value(raw['data'])
    if use_math and 'math' in raw: projected['math'] = json_value(raw['math'])
    if use_visual and 'visual' in raw: projected['visual'] = json_value(raw['visual'])
    return projected


def _low_priority(*, disk_background=True):
    """Lower only this thread, never the process or shared native pools."""
    try:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentThread.restype = wintypes.HANDLE
            kernel.SetThreadPriority.argtypes = (wintypes.HANDLE, ctypes.c_int)
            kernel.SetThreadPriority.restype = wintypes.BOOL
            handle = kernel.GetCurrentThread()
            # THREAD_MODE_BACKGROUND_BEGIN (CPU, I/O and memory); fallback
            # THREAD_PRIORITY_BELOW_NORMAL. Neither affects the whole process.
            return bool((disk_background and kernel.SetThreadPriority(handle, 0x00010000)) or
                        kernel.SetThreadPriority(handle, -1))
        if sys.platform.startswith('linux') and hasattr(os, 'setpriority'):
            tid = threading.get_native_id()
            os.setpriority(os.PRIO_PROCESS, tid,
                           min(19, os.getpriority(os.PRIO_PROCESS, tid) + 5))
            return True
    except (OSError, AttributeError):
        pass
    return False


def _writer(inbox, outbox, stop_event, path, events_path, record_state, callback_mode, progress_interval):
    priority = _low_priority(disk_background=False)
    # The writer must drain continuously: keep CPU below normal on Windows,
    # but do not starve disk I/O with THREAD_MODE_BACKGROUND_BEGIN.
    # Never mutate process-wide environment or native thread pool settings.
    from .audit import json_value
    from .snapshot import StateLog, COMMIT_STAGES
    from .algorithm import ALGORITHM_REVISION, ALGORITHM_CHANGE_LOG
    from .instruction_blocks import deferred
    import json
    log = file = None
    started = time.perf_counter(); cpu_start = time.thread_time()
    work = 0.; last_flush = time.monotonic(); last_progress = -1e30
    count = 0; profile_write_error=None; profile_write_s=0.; failure_file_error=None
    try:
        log = StateLog(path) if record_state else None
        # No nested compression worker: all processing already off the planner.
        if log is not None: log._background_owner = True
        file = open(events_path, 'w', encoding='utf-8', buffering=256*1024)
        outbox.put(('ready', priority))
        while not stop_event.is_set():
            try: ident, operations = inbox.get(timeout=.25)
            except queue.Empty:
                if time.monotonic()-last_flush >= 2:
                    file.flush(); last_flush = time.monotonic()
                continue
            if stop_event.is_set(): break
            t = time.perf_counter(); callbacks = []; result = None; stop = False
            for op in (op for packet in operations for op in expand_packet(packet)):
                kind = op[0]
                if kind == 'event':
                    _, raw, flags = op
                    text, summary, use_math, use_visual, defer_visual, instruction_math = flags
                    stage, level = raw['stage'], raw['level']
                    if stage=='failure' and failure_file_error and isinstance(raw.get('data'),dict):
                        raw['data']['logging_error']=failure_file_error
                    if log is not None: log.append(raw)
                    count += 1
                    # Determine whether any consumer needs the expensive JSON projection.
                    wants_callback = callback_mode == 'all'
                    if callback_mode == 'display':
                        wants_callback = level != 'DEBUG' or (use_visual and 'visual' in raw)
                    elif callback_mode == 'progress':
                        wants_callback = stage in ('chunks','strategy','rotation_field','field_shell_begin','deformation','complete','failure','fallback') or (progress_interval and raw['elapsed']-last_progress >= progress_interval)
                        if wants_callback: last_progress = raw['elapsed']
                    projected = None
                    if (text and not summary) or wants_callback:
                        projected = project_event(raw,use_math,use_visual)
                    if text:
                        if summary:
                            journal = {k:raw[k] for k in ('sequence','elapsed','stage','level','message')}
                            journal.update(schema=2,summary=True,context={k:v for k,v in raw['context'].items() if k!='chunk_frame'})
                            if stage=='run':journal.update(algorithm_revision=ALGORITHM_REVISION,algorithm_change_log=ALGORITHM_CHANGE_LOG)
                            if stage=='instruction':
                                journal['index']=raw.get('data',{}).get('index')
                                if instruction_math and 'math' in raw:journal['math']=json_value(raw['math'])
                        else: journal = projected
                        file.write(json.dumps(journal,allow_nan=False,separators=(',',':'))+'\n')
                    if stage in COMMIT_STAGES or level in ('WARNING','ERROR') or time.monotonic()-last_flush>=2:
                        file.flush(); last_flush=time.monotonic()
                    if wants_callback and not (defer_visual and deferred(projected)):
                        callbacks.append(projected)
                elif kind == 'state':
                    if log is not None:log.set_state(*op[1:])
                elif kind == 'material':
                    if log is not None:log.material(*op[1:])
                elif kind == 'failure_file':
                    try:
                        Path(op[1]).write_text(json.dumps(json_value(op[2]),indent=2,allow_nan=False),encoding='utf-8')
                        failure_file_error=None
                    except (OSError,ValueError) as exc:failure_file_error=str(exc)
                elif kind == 'profile':
                    started_profile=time.perf_counter()
                    target=Path(op[1]);temporary=target.with_suffix('.json.tmp')
                    try:
                        payload=op[2]
                        if target.name=='performance.json':
                            from .performance import collect_worker_reports
                            payload['parallel_geometry_reports']=collect_worker_reports(target)
                        temporary.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False),encoding='utf-8')
                        temporary.replace(target);profile_write_error=None
                    except (OSError,ValueError) as exc:profile_write_error=str(exc)
                    profile_write_s+=time.perf_counter()-started_profile
                elif kind == 'save':
                    file.flush()
                    if log is None:raise ValueError('Full-state logging is disabled')
                    # A destination failure must not terminate the live journal.
                    # Commit the source separately so source I/O failures remain fatal.
                    log.flush()
                    try:result=('ok',str(log.save(op[1])))
                    except (OSError,ValueError) as exc:result=('error',str(exc))
                    except Exception as exc:
                        import sqlite3
                        if not isinstance(exc,sqlite3.Error):raise
                        result=('error',str(exc))
                elif kind == 'flush':
                    file.flush()
                    if log is not None:log.flush()
                elif kind == 'close':
                    file.flush(); os.fsync(file.fileno()); file.close()
                    if log is not None:log.close()
                    stop=True
                else:raise ValueError('Unknown logging operation '+kind)
            work += time.perf_counter()-t
            stats = log.logging_statistics() if log is not None else {}
            stats.update(writer_work_s=work,writer_cpu_s=time.thread_time()-cpu_start,
                         writer_wall_s=time.perf_counter()-started,written_events=count,priority_lowered=priority,
                         profile_write_error=profile_write_error,profile_write_s=profile_write_s,failure_file_error=failure_file_error)
            outbox.put(('done',ident,result,stats,callbacks,stop))
            if stop:return
    except BaseException as exc:
        outbox.put(('error',type(exc).__name__,str(exc),traceback.format_exc()))
    finally:
        if log is not None and not log.closed:log.abort()
        if file is not None and not file.closed:file.close()


class BackgroundLog:
    """Single producer (Audit lock), bounded batches, ordered writer acknowledgments."""
    def __init__(self, path, events_path, record_state, callback=None, callback_mode='all', progress_interval=0):
        self.path=Path(path); self.closed=False; self.error=None
        self.callback_error=None;self.callback_error_reported=False
        self._callback=callback; self._cv=threading.Condition()
        self._batch=[]; self._batch_bytes=0; self._pending={}; self._pending_bytes=0
        self._packer=msgpack.Packer(use_bin_type=True,default=_wire_default)
        self._capture_s=0.; self._capture_count=0; self._fallback_count=0
        self._seq=0; self._ack=0; self._results={}; self._stats={}; self._ready=False
        self._last_send=time.monotonic(); self._wait=0.; self._peak=0; self._submitted=0; self._drain=0.
        self._backpressure_s=0.;self._backpressure_max_s=0.;self._backpressure_count=0;self._callback_cpu_s=0.
        self._batch_limit_waits=0;self._byte_limit_waits=0;self._peak_batches=0
        self._send_queue=queue.SimpleQueue(); self._out=queue.SimpleQueue()
        self._stop=threading.Event(); self._closing=False
        self._thread=threading.Thread(target=_writer,args=(self._send_queue,self._out,self._stop,str(path),str(events_path),record_state,callback_mode if callback else 'none',progress_interval),name='snlog-writer',daemon=True)
        self._thread.start()
        self._receiver=threading.Thread(target=self._receive,name='snlog-callbacks',daemon=True); self._receiver.start()
        try:
            deadline=time.monotonic()+30
            with self._cv:
                while not self._ready:
                    self._check()
                    if time.monotonic()>deadline:raise OSError('Background log writer startup timed out')
                    self._cv.wait(.1)
        except BaseException:
            self._cleanup();raise

    def _check(self):
        if self.error:raise OSError(self.error)
        if not self._receiver.is_alive() and not self._ready:raise OSError('Background log writer exited during startup')

    def check(self):
        # Hot path: the receiving thread detects thread termination and I/O errors.
        if self.error:raise OSError(self.error)
        if self.closed:raise OSError('Background log writer is closed')

    def _receive(self):
        _low_priority()
        while True:
            try:
                msg=self._out.get(timeout=.1)
            except queue.Empty:
                if self._thread.is_alive():continue
                # The writer may have queued its final message just before
                # exiting after our timeout. Drain that message first.
                try:msg=self._out.get_nowait()
                except queue.Empty:
                    with self._cv:
                        if not self.closed and (not self._closing or self._ack<self._seq):self.error=self.error or 'Background log writer exited unexpectedly'
                        self._cv.notify_all()
                    return
            kind=msg[0]
            if kind=='ready':
                with self._cv:self._ready=True;self._stats['priority_lowered']=msg[1];self._cv.notify_all()
            elif kind=='error':
                with self._cv:self.error=f'{msg[1]}: {msg[2]}';self._cv.notify_all()
                return
            else:
                _,ident,result,stats,callbacks,stop=msg
                callback_error=None
                callback_start=time.thread_time()
                try:
                    if self._callback:
                        for event in callbacks:self._callback(event)
                except Exception as exc:callback_error=f'Display callback: {exc}';self._callback=None
                with self._cv:
                    self._pending_bytes-=self._pending.pop(ident)
                    self._ack=ident;self._stats=stats
                    if result is not None:self._results[ident]=result
                    self._callback_cpu_s+=time.thread_time()-callback_start
                    if callback_error:self.callback_error=callback_error
                    self._cv.notify_all()
                if stop:return

    def enqueue(self, operation, *, publish=False, barrier=False, return_snapshot=False):
        self.check()
        started=time.perf_counter()
        try:detached=b'M'+self._packer.pack(operation)
        except (TypeError,ValueError,OverflowError):
            self._fallback_count+=1
            detached=b'P'+pickle.dumps(operation,protocol=5)
        size=len(detached)+64
        self._capture_count+=1;self._capture_s+=time.perf_counter()-started
        if self._batch and (self._batch_bytes+size>BATCH_BYTES or len(self._batch)>=BATCH_COUNT):self.publish()
        self._batch.append(detached); self._batch_bytes+=size
        if publish or barrier or self._batch_bytes>=BATCH_BYTES or len(self._batch)>=BATCH_COUNT or time.monotonic()-self._last_send>=.1:
            ident=self.publish()
            if barrier:return self.wait(ident)
        if return_snapshot:return detached

    def publish(self):
        if not self._batch:return self._seq
        started=time.perf_counter()
        with self._cv:
            # One oversized batch can proceed alone; never drop diagnostics.
            blocked=None
            size=self._batch_bytes+BATCH_METADATA_BYTES
            while self._pending and (len(self._pending)>=MAX_BATCHES or self._pending_bytes+size>BACKLOG_BYTES):
                if blocked is None:
                    blocked=time.perf_counter();self._backpressure_count+=1
                    self._batch_limit_waits+=int(len(self._pending)>=MAX_BATCHES)
                    self._byte_limit_waits+=int(self._pending_bytes+size>BACKLOG_BYTES)
                self._check();self._cv.wait(.1)
            if blocked is not None:
                waited=time.perf_counter()-blocked
                self._backpressure_s+=waited
                self._backpressure_max_s=max(self._backpressure_max_s,waited)
            self._check()
            self._seq+=1; ident=self._seq
            self._pending[ident]=size;self._pending_bytes+=size
            self._peak=max(self._peak,self._pending_bytes);self._submitted+=len(self._batch)
            self._peak_batches=max(self._peak_batches,len(self._pending))
        self._send_queue.put((ident,self._batch))
        self._batch=[];self._batch_bytes=0;self._last_send=time.monotonic()
        self._wait+=time.perf_counter()-started
        return ident

    def wait(self, ident):
        with self._cv:
            while self._ack<ident:
                self._check()
                if not self._receiver.is_alive() and self._ack<ident:raise OSError('Background log writer stopped before flush')
                self._cv.wait(.1)
            self._check(); return self._results.pop(ident,None)

    def needs_publish(self):
        return bool(self._batch) and time.monotonic()-self._last_send>=.1

    def progress(self):
        self.check()
        if self.needs_publish():self.publish()

    @property
    def backpressure_seconds(self):
        """Producer-only measured completed queue-capacity waits (seconds)."""
        return self._backpressure_s

    def logging_statistics(self):
        with self._cv:
            return dict(self._stats,producer_publish_s=self._wait,queued_bytes_estimate=self._pending_bytes+self._batch_bytes,
                        peak_queued_bytes_estimate=self._peak,backlog_byte_limit=BACKLOG_BYTES,
                        capture_s=self._capture_s,capture_count=self._capture_count,capture_fallback_count=self._fallback_count,ipc_fallback_count=0,
                        backpressure_wait_s=self._backpressure_s,backpressure_max_wait_s=self._backpressure_max_s,backpressure_count=self._backpressure_count,
                        batch_limit_waits=self._batch_limit_waits,byte_limit_waits=self._byte_limit_waits,
                        peak_pending_batches=self._peak_batches,backlog_batch_limit=MAX_BATCHES,
                        ipc_sender_cpu_s=0.,writer_backend="thread",callback_cpu_s=self._callback_cpu_s,callback_error=self.callback_error,
                        submitted_operations=self._submitted,pending_batches=len(self._pending),final_drain_s=self._drain)

    def save(self,target):
        status,result=self.enqueue(('save',str(target)),barrier=True)
        if status=='error':raise OSError(result)
        return Path(result)
    def flush(self):self.enqueue(('flush',),barrier=True)
    def _cleanup(self):
        self.closed=True
        self._stop.set()
        # No thread termination: the writer alone owns its open SQLite/file
        # handles. A blocked filesystem call cannot be interrupted safely.
        self._thread.join(timeout=5)
        self._receiver.join(timeout=2)

    def close(self):
        if self.closed:return
        started=time.perf_counter()
        try:
            self._closing=True
            self.enqueue(('close',),barrier=True)
            self._thread.join(timeout=10)
            if self._thread.is_alive():raise OSError('Background log writer did not exit')
            if self.callback_error and not self.callback_error_reported:
                self.callback_error_reported=True;raise OSError(self.callback_error)
        finally:
            self._drain=time.perf_counter()-started;self._cleanup()
