from __future__ import annotations

import contextlib
import contextvars
import json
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
from .snapshot import ArchivedState, StateLog

_context = contextvars.ContextVar("evaluation_context", default={})


class PlanningError(RuntimeError):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code, self.details = code, details


class Cancelled(PlanningError):
    def __init__(self):
        super().__init__("CANCELLED", "Slicing cancelled; no complete program was exported")


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


class Audit:
    def __init__(self, settings: Settings, directory=None, callback=None, *, defer_visual_callbacks=True):
        self.settings = settings
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.directory = Path(settings.run_directory if directory is None else directory).expanduser().resolve() / self.run_id
        self.output_directory = Path(settings.output_directory)
        if directory is not None and not self.output_directory.is_absolute():
            self.output_directory = Path(directory)/self.output_directory
        if any(part.casefold() == "old" for part in self.directory.parts):
            raise ValueError("The Old directory is excluded from this application")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "events.jsonl"
        self._file = self.events_path.open("w", encoding="utf-8", buffering=1)
        self.state_path = self.directory / "session.snlog"
        self.state_log = StateLog(self.state_path) if settings.record_state else None
        self._callback = callback
        self._defer_visual_callbacks=defer_visual_callbacks
        self._lock = threading.RLock()
        self._counter = 0
        self._start = time.monotonic()
        self.last = None
        self.in_memory_failure = None
        self._deadline = None
        self._deadline_details = {}
        self.cancel = threading.Event()
        self.pause = threading.Event()
        self.pause.set()
        self.emit("run", "Run created", data={"settings": settings.model_dump(), "python": platform.python_version(), "platform": platform.platform(), "schema": 1,
                  "algorithm_revision": ALGORITHM_REVISION, "algorithm_change_log": ALGORITHM_CHANGE_LOG,
                  "algorithm_changes": ALGORITHM_CHANGES})

    def checkpoint(self):
        pause_started = time.monotonic()
        while not self.pause.wait(0.1):
            if self.cancel.is_set():
                raise Cancelled()
        if self.cancel.is_set():
            raise Cancelled()
        if self._deadline is not None:
            self._deadline += time.monotonic()-pause_started
            if time.monotonic() > self._deadline:
                raise PlanningError("SEGMENT_TIME_LIMIT", "This source segment exceeded its planning time budget; no complete program was exported", **self._deadline_details)

    @contextlib.contextmanager
    def deadline(self, seconds, **details):
        previous = self._deadline, self._deadline_details
        self._deadline, self._deadline_details = time.monotonic()+seconds, details
        try:
            yield
        finally:
            self._deadline, self._deadline_details = previous

    @contextlib.contextmanager
    def optional_search_deadline(self,seconds=2.):
        parent=self._deadline
        now=time.monotonic()
        child=min(now+seconds,now+max(0.,parent-now)*.25) if parent is not None else now+seconds
        self._deadline=child
        try:yield
        finally:self._deadline=(parent+(self._deadline-child) if parent is not None else None)

    @contextlib.contextmanager
    def rotary_search_deadline(self):
        """Leave half of the remaining segment time for fallback."""
        parent = self._deadline
        if parent is None:
            yield
            return
        now = time.monotonic()
        child = now + max(0., parent-now)/2
        self._deadline = child
        try:
            yield
        finally:
            self._deadline = parent + (self._deadline-child)

    def emit(self, stage, message, *, level="INFO", data=None, math=None, visual=None):
        with self._lock:
            self._counter += 1
            event = {"schema": 1, "run_id": self.run_id, "sequence": self._counter, "elapsed": time.monotonic()-self._start, "utc": datetime.now(timezone.utc).isoformat(), "stage": stage, "message": message, "level": level, "context": dict(_context.get())}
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
            severity = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}
            keep = (self.settings.log_steps and severity[level] >= severity[self.settings.log_level]) or level in ("WARNING", "ERROR") or ((self.settings.record_replay or self.settings.visual_enabled) and visual is not None) or (math is not None and (self.settings.log_math or list_instruction_math))
            keep = keep or (stage == "resume_checkpoint" and self.settings.record_replay and self.state_log is None)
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
                except (OSError, ValueError) as exc:
                    if stage != "failure":
                        raise PlanningError("LOG_STORAGE", "Cannot write the text journal. Check the run directory's free space and permissions.", path=str(self.events_path), cause=str(exc)) from exc
                    event["logging_error"] = str(exc)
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

    @contextlib.contextmanager
    def scope(self, **context):
        token = _context.set({**_context.get(), **context})
        try:
            self.checkpoint()
            self.emit("evaluation", "Beginning "+str(context.get("evaluation", "evaluation")), level="DEBUG", data={"status": "begin"})
            yield
        except Exception as exc:
            if not getattr(exc, "_sn_slicer_logged", False):
                self.failure(exc)
                exc._sn_slicer_logged = True
            raise
        finally:
            _context.reset(token)

    def failure(self, exc):
        diagnostic = {"type": type(exc).__name__, "code": getattr(exc, "code", "UNEXPECTED_ERROR"), "error": str(exc), "details": getattr(exc, "details", {}), "context": dict(_context.get()), "previous_event": self.last, "traceback": traceback.format_exc(), "settings": self.settings.model_dump()}
        self.in_memory_failure = diagnostic
        try:
            (self.directory / "failure.json").write_text(json.dumps(json_value(diagnostic), indent=2, allow_nan=False), encoding="utf-8")
        except OSError as logging_exc:
            diagnostic["logging_error"] = str(logging_exc)
        self.emit("failure", str(exc), level="ERROR", data=diagnostic)

    def close(self):
        with self._lock:
            if not self._file.closed:
                try:
                    self._file.flush(); os.fsync(self._file.fileno())
                except OSError:
                    pass
                try: self._file.close()
                except OSError: pass
            if self.state_log:
                self.state_log.close()

    def set_state(self, key, value):
        with self._lock:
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

    def record_material(self, index, value):
        with self._lock:
            if self.state_log and not self.state_log.closed:
                try:
                    self.state_log.material(index, value, self._counter)
                except (OSError, sqlite3.Error) as exc:
                    self.state_log.abort()
                    raise PlanningError("LOG_STORAGE", "Cannot write deposited material to the full-state log", path=str(self.state_path), cause=str(exc)) from exc

    def save_snapshot(self, path, gui_state=None):
        with self._lock:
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
            if gui_state is not None:
                writer.set_state("interface", gui_state, self._counter)
            if self.in_memory_failure is not None:
                writer.set_state("result", {"stage": "failure", "data": self.in_memory_failure, "context": self.in_memory_failure["context"]}, self._counter)
            return writer.save(path)
