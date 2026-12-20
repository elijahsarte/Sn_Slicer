"""Bounded production-run timing, independent of state/replay logging.

Instrument selected algorithm boundaries rather than tracing every Python call.
Times are wall clock on the planning thread; native work and waits are included
in their caller. No per-call history is retained. No profiling changes planning.
"""
from contextvars import ContextVar
from functools import wraps
from inspect import isgeneratorfunction
from pathlib import Path
import json
import math
import os
import time

_active = ContextVar('sn_performance', default=None)
_clock = time.perf_counter_ns


def _worker_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Nonfinite worker timing")
    return value


def collect_worker_reports(path):
    """Worker report discovery can run on the background journal thread."""
    root=Path(path).parent
    paths=list((root/"performance-workers").glob("*.json"))
    paths.extend((root/"isolated_motion").glob("*/performance.json"))
    rows=[]
    for path in sorted(paths)[:1024]:
        try:
            # Reject nonfinite values anywhere in the report before the
            # owner's strict JSON writer or journal thread receives them.
            data=json.loads(path.read_text(encoding="utf-8"), parse_float=_worker_float,
                            parse_constant=_worker_float)
            if (not isinstance(data, dict) or not isinstance(data["status"], str)
                    or type(data["wall_s"]) not in (int, float) or data["wall_s"] < 0
                    or not isinstance(data["operations"], dict) or not isinstance(data["chunks"], dict)):
                continue
            rows.append({"file":str(path.relative_to(root)),"status":data["status"],"wall_s":data["wall_s"],"operations":data["operations"],"chunks":data["chunks"]})
        except (OSError,ValueError,KeyError,RecursionError):continue
    return rows


class Performance:
    def __init__(self, directory, context=lambda: {}, *, interval=15., max_layers=1024, filename="performance.json", write_files=True):
        self.path = Path(directory)/filename
        self.write_files = write_files
        self.worker_numeric = {}
        self.worker_numeric_count = 0
        self.worker_numeric_wall = 0
        self.context = context
        self.interval = int(interval*1e9)
        self.max_layers = max_layers
        self.started = self.last_write = _clock()
        self.operations = {}
        self.chunks = {}
        self.layers = {}
        self.stack = []
        self.calls = 0
        self.status = 'running'
        self.finished_at = None
        self.write_error = None
        self.write_ns = 0
        self.enabled = True
        self.cache_provider = lambda: {}
        self.logging_provider = lambda: {}
        self.write_sink = None
        self.progress_checks = 0

    @staticmethod
    def _add(rows, key, elapsed, exclusive):
        row = rows.get(key)
        if row is None:
            rows[key] = [1, elapsed, exclusive, elapsed]
        else:
            row[0] += 1; row[1] += elapsed; row[2] += exclusive
            if elapsed > row[3]: row[3] = elapsed

    def enter(self, name):
        frame = [name, _clock(), 0, self.context()]
        self.stack.append(frame)
        return frame

    def leave(self, frame):
        elapsed = _clock()-frame[1]
        self.stack.pop()
        exclusive = max(0, elapsed-frame[2])
        if self.stack: self.stack[-1][2] += elapsed
        self._add(self.operations, frame[0], elapsed, exclusive)
        context = frame[3]
        chunk = context.get('chunk')
        if chunk is not None:
            chunk = str(chunk)
            if chunk not in self.chunks and len(self.chunks) >= 1024: chunk = '<other>'
            self._add(self.chunks.setdefault(chunk, {}), frame[0], elapsed, exclusive)
            layer = context.get('layer')
            if layer is not None:
                key = f'{chunk}/{layer}'
                if key not in self.layers and len(self.layers) >= self.max_layers: key = '<other>'
                self._add(self.layers.setdefault(key, {}), frame[0], elapsed, exclusive)
        self.calls += 1
        # Limit clock checks and writes. Long individual operations are also
        # covered by checkpoint() on the audit's ordinary progress path.
        if not self.calls & 1023: self.checkpoint()

    def checkpoint(self):
        if _clock()-self.last_write >= self.interval: self.write()

    def progress(self):
        if _active.get() is not self: return
        self.progress_checks += 1
        if not self.progress_checks & 255: self.checkpoint()

    def _rows(self, rows, wall):
        return {name: {'calls': n, 'inclusive_s': total/1e9, 'exclusive_s': own/1e9,
                       'mean_s': total/n/1e9, 'max_s': peak/1e9,
                       'exclusive_percent_of_run_wall': 100*own/max(1, wall)}
                for name, (n,total,own,peak) in sorted(rows.items(), key=lambda item: -item[1][2])}

    def _worker_reports(self):
        return collect_worker_reports(self.path)

    def write(self):
        if not self.write_files: return
        now = _clock(); self.last_write = now
        wall = (self.finished_at if self.finished_at is not None else now)-self.started
        groups = {}
        for name, row in self.operations.items():
            group = name.split('.', 1)[0]
            dest = groups.setdefault(group, [0,0,0,0])
            for i in range(3): dest[i] += row[i]
            dest[3] = max(dest[3], row[3])
        # A group's inclusive sum can overlap within that group. Only self
        # time is additive. Active calls are not included in completed totals.
        from .algorithm import ALGORITHM_REVISION
        payload = {'schema': 1, 'algorithm_revision': ALGORITHM_REVISION,
                   'status': self.status, 'pid': os.getpid(), 'wall_s': wall/1e9,
                   'scope': 'planning thread; native calls and waits included; worker measurements separate (not additive with owner wall time); excludes post-run replay export',
                   'parallel_numeric_completed': {'seed_tasks': self.worker_numeric_count, 'summed_worker_wall_s': self.worker_numeric_wall/1e9, 'operations': self._rows(self.worker_numeric,self.worker_numeric_wall)},
                   'parallel_geometry_reports': self._worker_reports() if self.path.name=='performance.json' and self.write_sink is None else [],
                   'group_inclusive_note': 'sum of inclusive call times; may overlap',
                   'unattributed_or_in_progress_s': max(0,wall-sum(r[2] for r in self.operations.values()))/1e9,
                   'groups': self._rows(groups,wall), 'operations': self._rows(self.operations,wall),
                   'chunks': {k:self._rows(v,wall) for k,v in self.chunks.items()},
                   'layers': {k:self._rows(v,wall) for k,v in self.layers.items()},
                   'active_operations': [dict(name=f[0], elapsed_s=(now-f[1])/1e9) for f in self.stack],
                   'previous_write_error': self.write_error, 'cache_statistics': self.cache_provider(),
                   'layer_detail_limit': self.max_layers, 'prior_report_write_s': self.write_ns/1e9,
                   'logging_storage': self.logging_provider(),
                   'logging_storage_note': 'Writer wall and CPU times overlap planning. Producer capture/publish are included in planner timers; final drain is separate from planning wall.'}
        tmp = self.path.with_suffix('.json.tmp')
        try:
            if self.write_sink is None or not self.write_sink(self.path,payload):
                tmp.write_text(json.dumps(payload, separators=(',',':'), allow_nan=False), encoding='utf-8')
                os.replace(tmp,self.path)
            self.write_error = None
        except OSError as exc:
            # Profiling is diagnostic only: a write failure must not abort a slice.
            self.write_error = str(exc)
        finally:
            elapsed=_clock()-now
            self.write_ns+=elapsed
            if self.stack:self.stack[-1][2]+=elapsed


def timed(name):
    def decorate(fn):
        if isgeneratorfunction(fn):
            @wraps(fn)
            def generate(*args, **kwargs):
                gen=fn(*args, **kwargs)
                if _active.get() is None:
                    return (yield from gen)
                method=gen.__next__; arguments=()
                while True:
                    p=_active.get(); frame=p.enter(name) if p is not None else None
                    try:
                        item=method(*arguments)
                    except StopIteration as stop:
                        return stop.value
                    finally:
                        if p is not None:p.leave(frame)
                    # Never charge the consumer's work to the suspended generator.
                    try:
                        sent=yield item
                    except GeneratorExit:
                        gen.close();raise
                    except BaseException as exc:
                        method=gen.throw;arguments=(exc,)
                    else:
                        method=gen.send;arguments=(sent,)
            return generate
        @wraps(fn)
        def wrapped(*args, **kwargs):
            p = _active.get()
            if p is None: return fn(*args, **kwargs)
            frame = p.enter(name)
            try: return fn(*args, **kwargs)
            finally: p.leave(frame)
        return wrapped
    return decorate


def profile_run(fn):
    @wraps(fn)
    def wrapped(planner, *args, **kwargs):
        audit = planner.audit
        if not getattr(planner.settings, 'performance_profiling', True) or not hasattr(audit, 'performance_context'):
            return fn(planner,*args,**kwargs)
        p = Performance(audit.directory, audit.performance_context)
        audit.performance = p
        p.cache_provider = lambda: cache_statistics(getattr(planner, 'kinematics', None))
        p.logging_provider = lambda: (getattr(audit,'_background',None) or audit.state_log).logging_statistics() if (getattr(audit,'_background',None) or getattr(audit,'state_log',None)) is not None else {}
        p.write_sink = getattr(audit,'queue_performance_report',None) if getattr(audit,'_background',None) is not None else None
        token = _active.set(p)
        p.write()
        try:
            result = fn(planner,*args,**kwargs)
            p.status = 'complete'
            return result
        except BaseException as exc:
            p.status = ('declined' if getattr(exc,'code',None)=='MOTION_REUSE_DECLINED' else
                        'cancelled' if type(exc).__name__ in ('Cancelled','KeyboardInterrupt') else 'failed')
            raise
        finally:
            _active.reset(token)
            p.finished_at = _clock()
            p.write()
    return wrapped


def cache_statistics(kin):
    result={}
    if kin is not None and hasattr(kin,'numeric_search_counts'):
        result['Kinematics.numeric_search_counts']=dict(kin.numeric_search_counts)
    for owner in (kin,getattr(kin,'generic_ik',None)):
        if owner is None: continue
        for name, fn in vars(owner).items():
            if name.startswith('_cached_') and hasattr(fn,'cache_info'):
                info=fn.cache_info()._asdict()
                total=info['hits']+info['misses']
                info['hit_rate']=info['hits']/total if total else None
                result[type(owner).__name__+'.'+name]=info
    return result


def merge_numeric_worker(report):
    p=_active.get()
    if p is None or report is None:return
    wall,rows=report
    p.worker_numeric_count+=1;p.worker_numeric_wall+=wall
    for name,row in rows.items():
        dst=p.worker_numeric.setdefault(name,[0,0,0,0])
        for i in range(3):dst[i]+=row[i]
        dst[3]=max(dst[3],row[3])


def numeric_worker_call(fn, enabled):
    if not enabled:return fn(),None
    p=Performance('.',write_files=False)
    token=_active.set(p)
    try:
        result=fn()
        return result,(_clock()-p.started,p.operations)
    finally:_active.reset(token)


def geometry_worker_call(fn, audit, chunk_id):
    if not getattr(audit.settings,'performance_profiling',True):return fn()
    import hashlib
    root=audit.directory/'performance-workers'
    try:root.mkdir(exist_ok=True)
    except OSError:return fn()
    name=hashlib.sha256(str(chunk_id).encode()).hexdigest()[:20]+'.json'
    p=Performance(root,lambda:audit.context,filename=name,max_layers=64)
    audit.performance=p
    token=_active.set(p)
    p.write()
    try:
        result=fn();p.status='complete';return result
    except BaseException as exc:
        p.status=('declined' if getattr(exc,'code',None)=='MOTION_REUSE_DECLINED' else
                  'cancelled' if type(exc).__name__ in ('Cancelled','KeyboardInterrupt') else 'failed')
        raise
    finally:
        _active.reset(token);p.write();audit.performance=None
