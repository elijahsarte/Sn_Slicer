"""Durable terminal-session discovery; saved model/machine remain authoritative."""
import hashlib
import json
import os
from pathlib import Path

from .geometry import allowed_path
from .audit import PlanningError


def process_stamp(pid):
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD))
        kernel.GetProcessTimes.argtypes=(wintypes.HANDLE,*(ctypes.POINTER(wintypes.FILETIME),)*4)
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:return None
        try:
            code=wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value!=259:return None
            times=[wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle,*(ctypes.byref(t) for t in times)):return 'alive'
            return str((times[0].dwHighDateTime<<32)|times[0].dwLowDateTime)
        finally:kernel.CloseHandle(handle)
    try:
        os.kill(pid,0)
        stat=Path(f'/proc/{pid}/stat')
        return stat.read_text().rsplit(')',1)[1].split()[19] if stat.exists() else 'alive'
    except ProcessLookupError:return None
    except PermissionError:return 'alive'


def job_key(document,machine,settings,selected_chunks=None):
    config=settings.model_dump(exclude={'run_directory','output_directory','performance_profiling','background_logging'},exclude_none=True)
    if not config.get('prefer_geodesic_fields'):config.pop('prefer_geodesic_fields',None)
    data=[document.digest,machine.model_dump(),config,selected_chunks]
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def write_marker(directory,record):
    target=allowed_path(directory)/'terminal-session.json'
    temporary=target.with_suffix('.tmp')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(record,stream);stream.flush();os.fsync(stream.fileno())
    temporary.replace(target)


def latest_session(directory,key=None,include_stopped=False):
    root=allowed_path(directory)
    if not root.is_dir():return None
    # Inspect immediate run directories only. Never descend into Old.
    for child in sorted((p for p in root.iterdir() if p.name.casefold()!='old' and p.is_dir()),reverse=True):
        marker=child/'terminal-session.json'
        if not marker.is_file():continue
        try:record=json.loads(marker.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if key is not None and record.get('job_key')!=key:continue
        if record.get('status')=='complete':continue
        if record.get('status')=='active':
            stamp=process_stamp(record.get('pid',0))
            if stamp is not None and (stamp=='alive' or stamp==record.get('process_stamp')):
                if key is not None:
                    raise PlanningError('TERMINAL_JOB_ACTIVE','This matching terminal job is still running. Use --fresh only to start a separate run.',run=str(child))
                continue
        elif record.get('status')!='interrupted' and not include_stopped:continue
        log=child/'session.snlog'
        if log.is_file():
            from .snapshot import StateReader
            try:
                reader=StateReader(log,recover=True)
                try:
                    complete=reader.state('result',{}).get('stage')=='complete'
                    inputs_ready=reader.db.execute("SELECT 1 FROM state WHERE key='document'").fetchone() is not None
                    inherited_ready=reader.db.execute("SELECT 1 FROM state WHERE key='inherited_resume'").fetchone() is not None
                    needs_parent=record.get('fallback_log') and not inherited_ready and reader.db.execute('SELECT count(*) FROM instructions').fetchone()[0]==0
                finally:reader.close()
                if complete:continue
                if needs_parent:
                    parent=allowed_path(record['fallback_log'])
                    if parent.is_file():return parent
                if not inputs_ready:continue
            except (OSError,ValueError,__import__('sqlite3').Error):continue
            return log
    return None


def start_marker(directory,key,selected_chunks=None,fallback_log=None):
    record={'version':1,'job_key':key,'pid':os.getpid(),'process_stamp':process_stamp(os.getpid()),
            'status':'active','selected_chunks':selected_chunks}
    if fallback_log is not None:record['fallback_log']=str(fallback_log)
    write_marker(directory,record)
    return record
