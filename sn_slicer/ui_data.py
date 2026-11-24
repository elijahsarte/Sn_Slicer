"""Disk-backed GUI event history and a virtual table with a bounded cache."""
from __future__ import annotations

import json
import re
import queue
import tempfile
import threading
from pathlib import Path
from array import array
from collections import OrderedDict

from PySide6 import QtCore, QtGui
import numpy as np
from .instruction_blocks import interpolated_motion
from .replay_view import OVERLAY_STAGES, ReplayView


def display_text(text):
    """Keep source citations in logs/code, using method names in the UI."""
    text=re.sub(r'main\.ipynb(?:[^;\n]*cells?[^;\n]*)?', 'rotation-field method', str(text), flags=re.I)
    return re.sub(r'notebook[_ ]?', 'rotation-field ', text, flags=re.I)


def display_data(value):
    if isinstance(value, dict):
        return {display_text(k): display_data(v) for k, v in value.items()
                if not (k == 'source' and isinstance(v, str) and
                        ('main.ipynb' in v.lower() or 'notebook' in v.lower()))}
    if isinstance(value, (list, tuple)):
        return [display_data(v) for v in value]
    if isinstance(value, str):
        return display_text(value)
    return value


def diagnostic_preview(value, budget=None):
    """Bound inspector work before JSON formatting; full data stays on disk."""
    budget = [1500] if budget is None else budget
    budget[0] -= 1
    if budget[0] < 0: return "[More values in the full-state log]"
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return {"shape": list(value.shape), "dtype": str(value.dtype), "first_values": value.ravel()[:64].tolist(), "preview_only": True}
        return value.tolist()
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if budget[0] < 0:
                result["preview_only"] = True; break
            result[key] = diagnostic_preview(item, budget)
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 64:
            return {"length": len(value), "first_values": [diagnostic_preview(v, budget) for v in value[:64]], "preview_only": True}
        return [diagnostic_preview(v, budget) for v in value]
    return value


class EventSpool:
    """Thread-safe append, independent sequential reader, and lazy random access.

    Memory holds byte offsets/timestamps, not event payloads or an unbounded
    producer queue. Closing/replacing a run releases its file and index arrays.
    """
    def __init__(self, directory=None):
        if directory is not None:
            directory = Path(directory).expanduser().resolve()
            if any(part.casefold() == "old" for part in directory.parts):
                raise ValueError("The Old directory is excluded from this application")
            directory.mkdir(parents=True, exist_ok=True)
        self.file = tempfile.TemporaryFile(mode="w+b", buffering=0, dir=directory)
        self.offsets, self.lengths, self.times = array("Q"), array("Q"), array("d")
        self.lock = threading.RLock()
        self.cursor = 0
        self.cache = OrderedDict()
        self.closed = False
        self.replay_view = ReplayView()

    def __len__(self):
        return len(self.offsets)

    def put(self, event):
        # Solver/sample events remain in the full-state file; the live feed
        # needs high-level evaluations and visual changes only.
        from .instruction_blocks import deferred
        if deferred(event) or (event["level"] == "DEBUG" and not event.get("visual")):
            return
        payload = json.dumps(event, separators=(",", ":"), allow_nan=False).encode()+b"\n"
        with self.lock:
            offset = self.file.seek(0, 2)
            if self.file.write(payload) != len(payload):
                raise OSError("Incomplete display-history write; storage may be full")
            self.offsets.append(offset); self.lengths.append(len(payload)); self.times.append(event["elapsed"])
            position = len(self.offsets)-1
            self.replay_view.event(position, event)
            return position

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        with self.lock:
            if index < 0: index += len(self)
            if not 0 <= index < len(self): raise IndexError(index)
            if index in self.cache:
                self.cache.move_to_end(index); return self.cache[index]
            self.file.seek(self.offsets[index]); event = json.loads(self.file.read(self.lengths[index]))
            self.cache[index] = event
            while len(self.cache) > 24: self.cache.popitem(last=False)
            return event

    def get_nowait(self):
        with self.lock:
            if self.cursor >= len(self): raise queue.Empty
            event = self[self.cursor]; self.cursor += 1
            return event

    def close(self):
        with self.lock:
            if not self.closed:
                self.file.close(); self.cache.clear()
                self.offsets = array("Q"); self.lengths = array("Q"); self.times = array("d"); self.closed = True
                self.replay_view = ReplayView()

    def summary(self, index):
        return self[index]


class StateEventStore:
    """Read a complete state log without loading its events/arrays into RAM."""
    def __init__(self, reader):
        self.reader = reader
        table = "event_records" if reader.schema >= 2 else "events"
        first, last, count = reader.db.execute(f"SELECT min(sequence),max(sequence),count(*) FROM {table}").fetchone()
        if count and last-first+1 == count:
            self.sequences = range(first, last+1)
        else:
            self.sequences = array("Q", (row[0] for row in reader.db.execute(f"SELECT sequence FROM {table} ORDER BY sequence")))
        if reader.codec and reader.db.execute("SELECT 1 FROM event_types WHERE stage='chunk_begin' LIMIT 1").fetchone():
            hidden = [str(index) for index, payload in reader.db.execute('SELECT id,payload FROM contexts')
                      if reader.unpack(payload, arrays=False).get('shortcut_chunk')]
            if hidden:
                allowed = "'chunk_begin','chunk_complete','failure','shortcut_declined','instruction_shortcut'"
                self.sequences = array('Q', (r[0] for r in reader.db.execute(
                    f'SELECT e.sequence FROM event_records e JOIN event_types t ON e.type_id=t.id '
                    f"WHERE e.context_id NOT IN ({','.join(hidden)}) OR t.stage IN ({allowed}) ORDER BY e.sequence")))
        self.times = _EventTimes(self)
        self.summary_cache = OrderedDict()
        self.cursor = len(self.sequences)
        self.cache = OrderedDict()
        self.replay_view = ReplayView()

    def index_replay(self):
        from bisect import bisect_left
        completed = []
        for sequence, in self.reader.db.execute("SELECT sequence FROM events WHERE stage='chunk_complete' ORDER BY sequence"):
            data = self.reader.event(sequence)['data']
            if not data.get('already_indexed'):
                completed.append((data['first_instruction'], data['instructions'], sequence))
        group = 0
        previous_event = None
        for idx, (command, event) in enumerate(self.reader.instructions(include_event=True)):
            sequence = event['sequence']
            if event is not previous_event:
                interpolated = interpolated_motion(event)
                previous_event = event
            while group < len(completed) and idx >= completed[group][1]:
                group += 1
            if group < len(completed) and completed[group][0] <= idx < completed[group][1]:
                sequence = completed[group][2]
            position = bisect_left(self.sequences, sequence)
            if position < len(self.sequences) and self.sequences[position] == sequence:
                self.replay_view.motion(position, command, interpolated=interpolated)
            yield command
        marks = ",".join("?" for _ in OVERLAY_STAGES)
        query = (f"SELECT sequence,stage FROM events WHERE stage IN ({marks}) "
                 "AND (stage!='deposition_support' OR level='ERROR') "
                 "AND (stage!='collision' OR message!='Motion passed sampled collision checks') ORDER BY sequence")
        for sequence, stage in self.reader.db.execute(query, OVERLAY_STAGES):
            position = bisect_left(self.sequences, sequence)
            if position >= len(self.sequences) or self.sequences[position] != sequence:
                continue
            if stage in ("parallel_worker", "prepared_path", "assumed_substrate", "collision", "deposition_support"):
                visual = self.reader.event(sequence, arrays=False).get("visual")
                if not visual:
                    continue
            else:
                visual = {}
            self.replay_view.overlay(position, stage, visual)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        if index < 0: index += len(self)
        if not 0 <= index < len(self): raise IndexError(index)
        if index not in self.cache:
            event = self.reader.event(self.sequences[index])
            if event["stage"] == "instruction" and event.get("data", {}).get("instruction"):
                visual = event.setdefault("visual", {})
                visual.setdefault("instruction", event["data"]["instruction"])
                visual.setdefault("index", event["data"].get("index", 0))
            self.cache[index] = event
            while len(self.cache) > 8: self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def summary(self, index):
        if index not in self.summary_cache:
            row = self.reader.db.execute("SELECT sequence,elapsed,stage,level,message FROM events WHERE sequence=?", (self.sequences[index],)).fetchone()
            self.summary_cache[index] = dict(zip(("sequence", "elapsed", "stage", "level", "message"), row))
            if len(self.summary_cache) > 512: self.summary_cache.popitem(last=False)
        return self.summary_cache[index]

    def get_nowait(self):
        raise queue.Empty

    def close(self):
        self.sequences = range(0); self.cursor = 0
        self.cache.clear(); self.summary_cache.clear(); self.reader.close()


class _EventTimes:
    def __init__(self, store): self.store = store
    def __len__(self): return len(self.store)
    def __getitem__(self, index): return self.store.summary(index)["elapsed"]


class EventTableModel(QtCore.QAbstractTableModel):
    """Qt creates visible rows only. Full payloads stay in the spool on disk."""
    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.positions = array("Q")

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.positions)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 2

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if role == QtCore.Qt.ItemDataRole.DisplayRole and orientation == QtCore.Qt.Orientation.Horizontal:
            return ("Evaluation", "Detail")[section]

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self.positions): return None
        event = self.store.summary(self.positions[index.row()])
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            return display_text(event["stage"] if index.column() == 0 else event["message"])
        if role == QtCore.Qt.ItemDataRole.ForegroundRole and event["level"] in ("WARNING", "ERROR"):
            return QtGui.QColor("#9a600d" if event["level"] == "WARNING" else "#c13755")
        if role == QtCore.Qt.ItemDataRole.ToolTipRole:
            return f"Event {event['sequence']} · {event['elapsed']:.3f}s"

    def event(self, row):
        return self.store[self.positions[row]]

    def append_position(self, position):
        row = len(self.positions)
        self.beginInsertRows(QtCore.QModelIndex(), row, row)
        self.positions.append(position); self.endInsertRows()

    def clear(self, store=None):
        self.beginResetModel()
        if store is not None: self.store = store
        self.positions = array("Q"); self.endResetModel()
