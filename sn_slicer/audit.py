from __future__ import annotations

from .performance import timed

import contextlib
import contextvars
from collections import deque
import json
from math import isfinite
from itertools import chain
import os
import platform
import sqlite3
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import Settings
from .algorithm import ALGORITHM_REVISION, ALGORITHM_CHANGE_LOG, ALGORITHM_CHANGES
from .snapshot import ArchivedState, StateLog, COMMIT_STAGES

_context = contextvars.ContextVar("evaluation_context", default={})
_advisory_geometry = contextvars.ContextVar("advisory_geometry", default=False)
_advisory_path_motion = contextvars.ContextVar("advisory_path_motion", default=False)
PATH_RETRY_FAILURES = frozenset({'NO_ARRIVAL_ROUTE', 'BUILD_DIRECTION_UNREACHABLE', 'SEGMENT_TIME_LIMIT',
                                 'NO_DEPOSITION_ROUTE', 'UNSUPPORTED_MOTION'})
ADVISORY_GEOMETRY_ERRORS = frozenset({
    'FIELD_CELL_LIMIT', 'FIELD_MESHER_TIME_LIMIT', 'FIELD_SEARCH_TIME_LIMIT', 'FIELD_CHART_SEARCH', 'FIELD_REQUIRES_SUPPORT',
    'FIELD_SUBSTRATE_ORDER', 'FIELD_NORMAL_CHART', 'FIELD_DOMAIN_CONDITIONING', 'FIELD_DOMAIN_RECOVERY',
    'FIELD_DOMAIN_INTERSECTION', 'FIELD_DOMAIN_VOLUME', 'FIELD_SUBSTRATE_CHART', 'FIELD_FOLD',
    'FIELD_SUBSTRATE_UNRESOLVED', 'FIELD_VOID_WITNESS', 'OPEN_CONTOUR',
})


@contextlib.contextmanager
def advisory_geometry():
    """A scheduler probe can retain a bounded error without ending the run."""
    token = _advisory_geometry.set(True)
    try:
        yield
    finally:
        _advisory_geometry.reset(token)


@contextlib.contextmanager
def advisory_path_motion():
    token = _advisory_path_motion.set(True)
    try:
        yield
    finally:
        _advisory_path_motion.reset(token)


class PlanningError(RuntimeError):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code, self.details = code, details

    def as_reason(self):
        details = self.details.copy()
        causes = details.pop('causes', ())
        return dict(code=self.code, message=str(self), details=details, causes=list(causes))


class Cancelled(PlanningError):
    def __init__(self):
        super().__init__("CANCELLED", "Slicing cancelled; no complete program was exported")


def json_value(value):
    kind = type(value)
    if kind is float:
        return value if isfinite(value) else str(value)
    if kind is int or kind is str or kind is bool or value is None:
        return value
    if kind is dict:
        return {str(k): json_value(v) for k, v in value.items()}
    if kind is list or kind is tuple:
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        values = value.tolist()
        if value.dtype.kind in "biu": return values
        if value.dtype.kind == "f" and value.dtype.itemsize <= 8:
            if value.ndim==1 and value.size<64: finite=all(map(isfinite,values))
            elif value.ndim==2 and value.size<64: finite=all(map(isfinite,chain.from_iterable(values)))
            else: finite=np.isfinite(value).all()
            if finite:return values
        return json_value(values)
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _solver_snapshot(value):
    """Capture the value now, defer costly array-to-JSON work until failure.

    The ring contains only the last 40 evaluations. Numeric arrays are copied
    (including views), never retained by reference; object arrays and unusual
    values use the original JSON conversion immediately.
    """
    kind=type(value)
    if kind is dict:return {str(k):_solver_snapshot(v) for k,v in value.items()}
    if kind is list or kind is tuple:
        if len(value) and all(type(v) is str for v in value):return list(value)
        return [_solver_snapshot(v) for v in value]
    if kind is np.ndarray and value.dtype.kind in 'biuf' and value.dtype.itemsize<=8:
        return value.copy()
    if kind is int or kind is str or kind is bool or value is None:return value
    return json_value(value)


SOLVER_HISTORY_SIZE = 40
_SEVERITY = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}
_RECENT_FIELDS = frozenset(('point','normal','tangent','start','end','midpoint','depth',
                          'seed','feasible','position_error','orientation_error',
                          'tangent_error','score','rotary','remaining_work',
                          'work_limit','time_limit','collision','clearance',
                          'reason','pair','q','mode','instruction','index','iteration'))


class Audit:
    def __init__(self, settings: Settings, directory=None, callback=None, *, defer_visual_callbacks=True, background=False, callback_mode="all", progress_interval=0):
        self.settings = settings
        background = background and getattr(settings,"background_logging",True) and os.environ.get("SN_SLICER_POWER_LOSS_PROTECTION")!="1"
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.directory = Path(settings.run_directory if directory is None else directory).expanduser().resolve() / self.run_id
        self.output_directory = Path(settings.output_directory)
        if directory is not None and not self.output_directory.is_absolute():
            self.output_directory = Path(directory)/self.output_directory
        if any(part.casefold() == "old" for part in self.directory.parts):
            raise ValueError("The Old directory is excluded from this application")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "events.jsonl"
        self._file = None if background else self.events_path.open("w", encoding="utf-8", buffering=256*1024 if settings.record_state else 1)
        self._text_pending=False
        self._last_text_flush=time.monotonic()
        self.state_path = self.directory / "session.snlog"
        self._background = None
        if background:
            from .background_log import BackgroundLog
            self._background = BackgroundLog(self.state_path, self.events_path, settings.record_state, callback, callback_mode, progress_interval)
        self.state_log = (self._background if background else StateLog(self.state_path)) if settings.record_state else None
        self._callback = callback
        self._defer_visual_callbacks=defer_visual_callbacks
        self._lock = threading.RLock()
        self._counter = 0
        self._start = time.monotonic()
        self._last_packet=None
        self.last = None
        self.in_memory_failure = None
        # Compact, bounded diagnostics maintained even if full-state logging
        # or per-iteration text logging is disabled. Do not retain meshes.
        self._recent_solver = deque(maxlen=SOLVER_HISTORY_SIZE)
        self._recent_segments = deque(maxlen=20)
        self._recent_planning_events = deque(maxlen=48)
        self._current_segment = None
        self._completed_solver_result = None
        self._deadline = None
        self._deadline_details = {}
        self._paused_seconds = 0.
        self.cancel = threading.Event()
        self.pause = threading.Event()
        self.pause.set()
        self._runtime_changes = deque()
        self.performance = None
        self.emit("run", "Run created", data={"settings": settings.model_dump(), "python": platform.python_version(), "platform": platform.platform(), "schema": 1,
                  "algorithm_revision": ALGORITHM_REVISION, "algorithm_change_log": ALGORITHM_CHANGE_LOG,
                  "algorithm_changes": ALGORITHM_CHANGES})

    @property
    def last(self):
        if self._last_packet is not None:
            from .background_log import last_event
            self._last=last_event(self._last_packet)
            self._last_packet=None
        return self._last

    @last.setter
    def last(self,value):
        self._last=value;self._last_packet=None

    def request_runtime_option(self, name, value):
        """Queue a validated change; the GUI never mutates a working planner."""
        from .runtime_options import validate_live_change
        validate_live_change(self.settings, name, value)
        with self._lock:
            self._runtime_changes.append((name, value))

    def _apply_runtime_options(self):
        # Apply on the planning thread, never from the Qt GUI thread. Preserve
        # the audit's original start settings and also record each transition.
        # An empty queue is the normal case. A concurrent enqueue after this
        # check is handled at the next checkpoint, just as after lock release.
        if not self._runtime_changes:
            return
        with self._lock:
            changes = list(self._runtime_changes)
            self._runtime_changes.clear()
        for name, value in changes:
            old = getattr(self.settings, name)
            if old == value:
                continue
            setattr(self.settings, name, value)
            self.emit('runtime_option', 'Applied live slicing option at checkpoint',
                      data={'option': name, 'old': old, 'new': value,
                            'applies_to': 'subsequent planning only'})

    def performance_context(self):
        return _context.get()

    def queue_performance_report(self, path, payload):
        if self._background is None or self._background.closed:return False
        with self._lock:self._background.enqueue(('profile',str(path),payload),publish=True)
        return True

    def _background_progress(self):
        if self._background is not None and not self._background.closed:
            try:
                self._background.check()
                self._check_display_storage()
                if self._background.needs_publish():
                    with self._lock:self._background.progress()
            except OSError as exc:raise self._storage_error(exc) from exc

    def _journal_wait_seconds(self):
        # Only measured queue-capacity blocking, not all logger work or CPU time.
        return getattr(self._background, 'backpressure_seconds', 0.0)

    def _planning_clock(self):
        return time.monotonic() - self._journal_wait_seconds()

    @property
    def _deadline(self):
        # External recovery code uses absolute monotonic deadlines. Internally
        # retain a planning-clock deadline so nested scopes share the same
        # accounting and a journal stall is credited exactly once.
        value = self._planning_deadline
        return None if value is None else value + self._journal_wait_seconds()

    @_deadline.setter
    def _deadline(self, value):
        self._planning_deadline = None if value is None else value - self._journal_wait_seconds()

    def checkpoint(self):
        self._background_progress()
        if getattr(self,"performance",None) is not None and self.performance.status == "running":
            self.performance.progress()
        if self._planning_deadline is None and self.pause.is_set():
            if self.cancel.is_set():
                raise Cancelled()
            if self._runtime_changes:
                self._apply_runtime_options()
            return
        pause_started = None if self.pause.is_set() else self._planning_clock()
        while pause_started is not None and not self.pause.wait(0.1):
            self._background_progress()
            if self.cancel.is_set():
                raise Cancelled()
        if self.cancel.is_set():
            raise Cancelled()
        if pause_started is not None and self._planning_deadline is not None:
            # Planning time already excludes journal backpressure during pause.
            paused = max(0., self._planning_clock() - pause_started)
            self._paused_seconds = getattr(self, '_paused_seconds', 0.) + paused
            self._planning_deadline += paused
        self._apply_runtime_options()
        if self._planning_deadline is not None:
            if self._planning_clock() > self._planning_deadline:
                raise PlanningError("SEGMENT_TIME_LIMIT", "Slicing timed out because this segment took too long.", **self._deadline_details)

    def remaining_deadline(self):
        """Seconds left in the active planning deadline, or None if unbounded."""
        if self._planning_deadline is None:
            return None
        return max(0., self._planning_deadline - self._planning_clock())

    @contextlib.contextmanager
    def deadline(self, seconds, **details):
        previous = self._planning_deadline, self._deadline_details
        paused_at_entry = getattr(self, "_paused_seconds", 0.)
        self._planning_deadline, self._deadline_details = self._planning_clock()+seconds, details
        try:
            yield
        finally:
            self._planning_deadline, self._deadline_details = previous
            # Propagate only actual pauses, never a child budget renewal.
            if self._planning_deadline is not None:
                self._planning_deadline += getattr(self, "_paused_seconds", 0.) - paused_at_entry

    @contextlib.contextmanager
    def split_deadline(self, fraction=.5, *, reserve=0.):
        """Reserve bounded time of the enclosing deadline for one recursive half.

        With `reserve > 0`, leave that many seconds (capped at half the
        remaining time) for the sibling; otherwise keep `fraction` of the
        remaining time. The parent absolute deadline is restored on exit, so
        unused time is available to the sibling and no recursion can extend
        the enclosing segment allowance.
        """
        previous = self._planning_deadline, self._deadline_details
        paused_at_entry = getattr(self, "_paused_seconds", 0.)
        if self._planning_deadline is not None:
            now = self._planning_clock()
            remaining = max(0., self._planning_deadline-now)
            if reserve > 0.:
                keep = remaining-min(float(reserve), remaining*.5)
            else:
                keep = remaining*float(fraction)
            self._planning_deadline = now + max(0., keep)
        try:
            yield
        finally:
            self._planning_deadline, self._deadline_details = previous
            if self._planning_deadline is not None:
                self._planning_deadline += getattr(self, "_paused_seconds", 0.) - paused_at_entry

    @contextlib.contextmanager
    def optional_search_deadline(self,seconds=2.):
        parent=self._planning_deadline
        now=self._planning_clock()
        child=min(now+seconds,now+max(0.,parent-now)*.25) if parent is not None else now+seconds
        self._planning_deadline=child
        try:yield
        finally:self._planning_deadline=(parent+(self._planning_deadline-child) if parent is not None else None)

    @contextlib.contextmanager
    def rotary_search_deadline(self):
        """Leave half of the remaining segment time for fallback."""
        parent = self._planning_deadline
        if parent is None:
            yield
            return
        now = self._planning_clock()
        child = now + max(0., parent-now)/2
        self._planning_deadline = child
        try:
            yield
        finally:
            self._planning_deadline = parent + (self._planning_deadline-child)

    @timed('logging.audit_event')
    def emit(self, stage, message, *, level="INFO", data=None, math=None, visual=None):
        with self._lock:
            self._counter += 1
            event = {"schema": 1, "run_id": self.run_id, "sequence": self._counter, "elapsed": time.monotonic()-self._start, "utc": datetime.now(timezone.utc).isoformat(), "stage": stage, "message": message, "level": level, "context": dict(_context.get())}
            # Ring-buffer the immediately preceding distinct planning stages.
            # Exclude dense solver callbacks (captured separately) and large
            # mesh/array payloads so the failure JSON remains reasonably sized.
            if stage not in ('ik_iteration','failure'):
                selected = {}
                if isinstance(data, dict):
                    for key,value in data.items():
                        if key not in _RECENT_FIELDS or isinstance(value,dict):continue
                        if isinstance(value,np.ndarray):
                            if value.size>32:continue
                        elif isinstance(value,(list,tuple)):
                            if len(value)>32:continue
                            if any(isinstance(x,(list,tuple,np.ndarray)) for x in value):
                                try:
                                    if np.asarray(value).size>32:continue
                                except (ValueError,TypeError):continue
                        selected[key]=json_value(value)
                self._recent_planning_events.append({
                    'sequence': self._counter, 'elapsed': event['elapsed'],
                    'stage':stage, 'level':level, 'message':message,
                    'context':{key:value for key,value in event['context'].items() if key!='chunk_frame'},
                    'data':selected})
            if self._background is not None:
                return self._emit_background(event, data, math, visual)
            if self.state_log and not self.state_log.closed:
                # The single-file log is independent of text verbosity and
                # visualization: keep rejected candidates and mathematics too.
                full = {**event}
                if data is not None: full["data"] = data
                if math is not None: full["math"] = math
                if visual is not None: full["visual"] = visual
                try:
                    self.state_log.append(full)
                except (OSError, sqlite3.Error) as exc:
                    self.state_log.abort()
                    if stage != "failure":
                        raise PlanningError("LOG_STORAGE", "Cannot write the full-state log. Check the run directory's free space and permissions.", path=str(self.state_path), cause=str(exc)) from exc
            if data is not None:
                event["data"] = json_value(data)
            list_instruction_math = stage == "instruction" and self.settings.instruction_math
            if math is not None and (self.settings.log_math or list_instruction_math):
                event["math"] = json_value(math)
            if visual is not None and (self.settings.visual_enabled or self.settings.record_replay or stage == 'support_proposal'):
                event["visual"] = json_value(visual)
            self.last = event
            keep = (self.settings.log_steps and _SEVERITY[level] >= _SEVERITY[self.settings.log_level]) or level in ("WARNING", "ERROR") or ((self.settings.record_replay or self.settings.visual_enabled) and visual is not None) or (math is not None and (self.settings.log_math or list_instruction_math))
            keep = keep or (stage in ("resume_checkpoint","resume_edge_checkpoint","resume_path_state") and self.settings.record_replay and self.state_log is None)
            keep = keep or (stage == 'schedule_batch' and self.settings.record_replay and self.state_log is None)
            if keep:
                try:
                    journal = event
                    if self.state_log and not self.state_log.closed and self.settings.text_log_detail == "summary" and level not in ("WARNING", "ERROR"):
                        # The full-state file is the authoritative record. Avoid
                        # duplicating every coordinate/visual in a second log.
                        journal = {k:event[k] for k in ("sequence", "elapsed", "stage", "level", "message")}
                        journal.update(schema=2, summary=True, context={k:v for k,v in event["context"].items() if k != "chunk_frame"})
                        if stage == "run":
                            journal.update(algorithm_revision=ALGORITHM_REVISION, algorithm_change_log=ALGORITHM_CHANGE_LOG)
                        if stage == "instruction":
                            journal["index"] = event.get("data", {}).get("index")
                            if list_instruction_math and "math" in event:
                                journal["math"] = event["math"]
                    self._file.write(json.dumps(journal, allow_nan=False, separators=(",", ":")) + "\n")
                    self._text_pending=True
                except (OSError, ValueError) as exc:
                    if stage != "failure":
                        raise PlanningError("LOG_STORAGE", "Cannot write the text journal. Check the run directory's free space and permissions.", path=str(self.events_path), cause=str(exc)) from exc
                    event["logging_error"] = str(exc)
            # Publish at recovery boundaries and errors; batch ordinary lines.
            if self._text_pending and (stage in COMMIT_STAGES or level in ('WARNING','ERROR') or time.monotonic()-self._last_text_flush>=2.):
                try:self._flush_text()
                except OSError as exc:
                    if stage!='failure':
                        raise PlanningError('LOG_STORAGE','Cannot flush the text journal.',path=str(self.events_path),cause=str(exc)) from exc
                    event['logging_error']=str(exc)
            if self._callback:
                from .instruction_blocks import deferred
                if self._defer_visual_callbacks and deferred(event):
                    return event
                try:
                    self._callback(event)
                except OSError as exc:
                    self._callback = None
                    if stage != "failure":
                        raise PlanningError("DISPLAY_STORAGE", "Cannot write the disk-backed display history. Check the selected run directory's free space.", cause=str(exc)) from exc
            return event

    def _check_display_storage(self):
        if self._background.callback_error and not self._background.callback_error_reported:
            self._background.callback_error_reported=True
            raise PlanningError('DISPLAY_STORAGE','Cannot write the disk-backed display history.',cause=self._background.callback_error)

    def _storage_error(self, exc):
        return PlanningError('LOG_STORAGE', 'Background logging failed. Check run-directory storage and permissions.', path=str(self.state_path), cause=str(exc))

    def _emit_background(self, event, data, math, visual):
        stage, level = event['stage'], event['level']
        raw = event
        if data is not None:raw['data']=data
        if math is not None:raw['math']=math
        if visual is not None:raw['visual']=visual
        s=self.settings
        instruction_math=stage=='instruction' and s.instruction_math
        use_math=s.log_math or instruction_math
        use_visual=s.visual_enabled or s.record_replay or stage=='support_proposal'
        keep=(s.log_steps and _SEVERITY[level]>=_SEVERITY[s.log_level]) or level in ('WARNING','ERROR') or ((s.record_replay or s.visual_enabled) and visual is not None) or (math is not None and use_math)
        keep=keep or (stage in ('resume_checkpoint','resume_edge_checkpoint','resume_path_state','schedule_batch') and s.record_replay and self.state_log is None)
        summary=self.state_log is not None and s.text_log_detail=='summary' and level not in ('WARNING','ERROR')
        # The background queue owns a detached copy. Keep a second reference
        # to that immutable snapshot for the preceding-event failure diagnostic.
        try:
            self._last_packet=self._background.enqueue(('event',raw,(keep,summary,use_math,use_visual,self._defer_visual_callbacks,instruction_math)),publish=stage in COMMIT_STAGES or level in ('WARNING','ERROR'),return_snapshot=True)
        except OSError as exc:
            if stage!='failure':raise self._storage_error(exc) from exc
            self.last={**{k:v for k,v in event.items() if k not in ('data','math','visual')},'logging_error':str(exc)}
        if stage!='failure':self._check_display_storage()
        # Internal planning callers do not consume this return value. The
        # exact projected preceding event is available lazily through last.
        return raw

    @timed('logging.seed_batch')
    def replay_seed_events(self, events):
        """Ingest already-computed worker records in original seed order.

        Repeated headers and context are transferred once per consecutive
        group. Checkpoints still occur every 64 source records; all events
        retain their own sequence and owner-observation timestamp. The
        diagnostic ring and result are updated exactly as in serial replay.
        """
        if self._background is None:
            for i,(name,args,kwargs) in enumerate(events):
                if i and i%64==0:self.checkpoint()
                callback=getattr(self,name,None)
                if callback is not None:callback(*args,**kwargs)
            return
        with self._lock:
            entries=[]
            def flush():
                if not entries:return
                s=self.settings
                header={'schema':1,'run_id':self.run_id,'stage':'ik_iteration','message':'Inverse kinematics residual','level':'DEBUG','context':dict(_context.get())}
                keep=(s.log_steps and _SEVERITY[s.log_level]<=_SEVERITY['DEBUG']) or s.log_math
                flags=(keep,self.state_log is not None and s.text_log_detail=='summary',s.log_math,s.visual_enabled or s.record_replay,self._defer_visual_callbacks,False)
                try:self._last_packet=self._background.enqueue(('solver_batch',header,flags,entries),return_snapshot=True)
                except OSError as exc:raise self._storage_error(exc) from exc
                entries.clear()
            try:
                for i,(name,args,kwargs) in enumerate(events):
                    if i and i%64==0:
                        flush();self.checkpoint()
                    if name=='emit' and tuple(args)==('ik_iteration','Inverse kinematics residual') and kwargs.keys()=={'level','math'} and kwargs['level']=='DEBUG':
                        self._counter+=1
                        entries.append((self._counter,time.monotonic()-self._start,datetime.now(timezone.utc).isoformat(),kwargs['math']))
                    elif name=='record_solver_evaluation':
                        self.record_solver_evaluation(*args,**kwargs)
                    else:
                        flush()
                        callback=getattr(self,name,None)
                        if callback is not None:callback(*args,**kwargs)
            finally:flush()

    @contextlib.contextmanager
    def scope(self, **context):
        token = _context.set({**_context.get(), **context})
        try:
            self.checkpoint()
            self.emit("evaluation", "Beginning "+str(context.get("evaluation", "evaluation")), level="DEBUG", data={"status": "begin"})
            yield
        except Exception as exc:
            deferred_path = (_advisory_path_motion.get() and isinstance(exc, PlanningError)
                             and exc.code in PATH_RETRY_FAILURES)
            if deferred_path and not hasattr(exc, '_sn_slicer_path_failure_context'):
                exc._sn_slicer_path_failure_context = dict(_context.get())
            deferred = (deferred_path or (_advisory_geometry.get() and isinstance(exc, PlanningError)
                                         and exc.code in ADVISORY_GEOMETRY_ERRORS))
            if not deferred and not getattr(exc, "_sn_slicer_logged", False):
                self.failure(exc)
                exc._sn_slicer_logged = True
            raise
        finally:
            _context.reset(token)

    def record_segment_geometry(self, start, end, normal, tangent, depth, remaining_work, *, midpoint=None):
        """Preserve actual segment geometry before a checkpoint can time out."""
        sample = json_value({"start": start, "end": end, "point": end, "normal": normal,
                             "tangent": tangent, "depth": depth,
                             "remaining_work": remaining_work, "midpoint": midpoint,
                             "context": dict(_context.get())})
        self._current_segment = sample
        self._recent_segments.append(sample)

    def record_solver_evaluation(self, sample):
        """Retain the most recent real residual evaluations, without I/O."""
        self._recent_solver.append(_solver_snapshot({**sample, 'context': dict(_context.get())}))

    def record_solver_result(self, sample):
        self._completed_solver_result = json_value({**sample, 'context': dict(_context.get())})

    def failure(self, exc):
        context = getattr(exc, '_sn_slicer_path_failure_context', dict(_context.get()))
        diagnostic = {"type": type(exc).__name__, "code": getattr(exc, "code", "UNEXPECTED_ERROR"), "error": str(exc), "details": getattr(exc, "details", {}), "context": context, "previous_event": self.last, "traceback": traceback.format_exc(), "settings": self.settings.model_dump()}
        # The old failure record included only the final stage/traceback.
        # These samples are actual quantities obtained during planning, not
        # geometry guessed from the traceback. Missing Jacobian columns remain
        # explicitly missing; the solver's exact last result is included only
        # where least_squares returned normally.
        from .json_geometry import observed_jacobian
        recent = [json_value(sample) for sample in self._recent_solver]
        diagnostic['geometry_debug'] = {
            'schema': 1,
            'coordinate_frames': {
                'point_part/start/end/normal_part/tangent_part': 'model / part-space millimeters (directions unitless)',
                'target_world/tcp_world/position_error_world/normal_world/tool_up_world': 'world-space millimeters (directions unitless)',
                'q': 'machine joint units; not a 3D spatial vector',
                'residual': 'weighted, unitless least-squares residual vector',
                'bed_part_to_world': '4x4 homogeneous transform; when recorded',
                'jacobian': 'residual derivatives with respect to joint coordinates',
            },
            'current_segment': self._current_segment,
            'recent_segments': list(self._recent_segments)[-12:],
            'recent_planning_events': list(self._recent_planning_events),
            'recent_solver_evaluations': recent,
            'finite_difference_jacobian': observed_jacobian(recent),
            'last_completed_solver_result': self._completed_solver_result,
            'equations': {
                'target_world': 'T_bed(q) @ [point_part, 1] (or point directly for world-space solve)',
                'position_error_world': 'TCP(q) - target_world [millimeters]',
                'weighted_position_residual': '10 * (TCP(q) - target_world)',
                'weighted_normal_residual': '10 * (tool_up_world(q) - normal_world)',
                'weighted_tangent_residual': '4 * (tangent_world - tool_tangent_world(q)) when rotary=True',
                'weighted_joint_regularizer': '1e-5 * (q-current_q)/(joint_max-joint_min)',
                'scipy_half_squared_cost': '0.5 * sum(weighted_residual_i**2)',
                'finite_difference_jacobian': 'J_ij estimated from recorded pairs differing only in q_j: (r_i(q+h e_j)-r_i(q))/h. Unobserved columns are not assumed.',
            },
            'limitations': 'Observed finite differences are NOT the solver internal Jacobian. Joint/pose history prior to these samples may require session.snlog. No unrecorded values are invented.',
        }
        self.in_memory_failure = diagnostic
        try:
            if self._background is not None and not self._background.closed and not self._background.error:
                with self._lock:self._background.enqueue(('failure_file',str(self.directory/'failure.json'),diagnostic),publish=True)
            else:
                (self.directory / "failure.json").write_text(json.dumps(json_value(diagnostic), indent=2, allow_nan=False), encoding="utf-8")
        except OSError as logging_exc:
            diagnostic["logging_error"] = str(logging_exc)
        self.emit("failure", str(exc), level="ERROR", data=diagnostic)

    def _flush_text(self):
        if self._file is not None and not self._file.closed:
            self._file.flush()
            self._text_pending=False
            self._last_text_flush=time.monotonic()

    def close(self):
        with self._lock:
            if self._background is not None:
                try:self._background.close()
                except OSError:
                    if self.performance is not None:self.performance.status='failed'
                    raise
                finally:
                    if self.performance is not None:
                        self.performance.write_sink=None
                        self.performance.write()
                return
            if not self._file.closed:
                try:
                    self._flush_text(); os.fsync(self._file.fileno())
                except OSError:
                    pass
                try: self._file.close()
                except OSError: pass
            if self.state_log:
                self.state_log.close()

    @timed('logging.state')
    def set_state(self, key, value):
        with self._lock:
            if self._background is not None:
                if self.state_log is not None:
                    try:self._background.enqueue(('state',key,value,self._counter))
                    except OSError as exc:raise self._storage_error(exc) from exc
                return
            if self.state_log and not self.state_log.closed:
                try:
                    self.state_log.set_state(key, value, self._counter)
                except (OSError, sqlite3.Error) as exc:
                    self.state_log.abort()
                    raise PlanningError("LOG_STORAGE", "Cannot write the full-state log. Free space or choose a new run directory to resume.", path=str(self.state_path), cause=str(exc)) from exc

    @contextlib.contextmanager
    def transaction(self):
        """Keep a selected instruction and its material update coherent on save."""
        with self._lock:
            yield

    @timed('logging.material')
    def record_material(self, index, value):
        with self._lock:
            if self._background is not None:
                if self.state_log is not None:
                    try:self._background.enqueue(('material',index,value,self._counter))
                    except OSError as exc:raise self._storage_error(exc) from exc
                return
            if self.state_log and not self.state_log.closed:
                try:
                    self.state_log.material(index, value, self._counter)
                except (OSError, sqlite3.Error) as exc:
                    self.state_log.abort()
                    raise PlanningError("LOG_STORAGE", "Cannot write deposited material to the full-state log", path=str(self.state_path), cause=str(exc)) from exc

    def save_snapshot(self, path, gui_state=None):
        with self._lock:
            self._flush_text()
            if not self.state_log:
                raise ValueError("Enable full-state logging before slicing to capture all evaluations")
            if self.state_log.closed:
                # A closed writer may be on a full drive. Add snapshot metadata
                # only after copying to the chosen destination.
                path = ArchivedState(self.state_path).save_snapshot(path, gui_state)
                if self.in_memory_failure is not None:
                    with contextlib.closing(StateLog(path, existing=True)) as writer:
                        writer.set_state("result", {"stage": "failure", "data": self.in_memory_failure, "context": self.in_memory_failure["context"]}, self._counter)
                        writer.flush();writer.db.execute('PRAGMA journal_mode=DELETE')
                return path
            writer = self.state_log
            if self._background is not None:
                if gui_state is not None:writer.enqueue(('state','interface',gui_state,self._counter))
                if self.in_memory_failure is not None:writer.enqueue(('state','result',{'stage':'failure','data':self.in_memory_failure,'context':self.in_memory_failure['context']},self._counter))
                return writer.save(path)
            if gui_state is not None:
                writer.set_state("interface", gui_state, self._counter)
            if self.in_memory_failure is not None:
                writer.set_state("result", {"stage": "failure", "data": self.in_memory_failure, "context": self.in_memory_failure["context"]}, self._counter)
            return writer.save(path)
