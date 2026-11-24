"""One-file, streaming, inspectable state logs. SQLite + JSON/NumPy; no pickle.

Large arrays are compressed and content-addressed, so field data is stored once
instead of being copied into every evaluation. The live file is checkpointed in
small transactions; save() creates a consistent single-file database backup.
"""
from __future__ import annotations

import hashlib
from contextlib import closing
import io
import lzma
import json
from math import isfinite
import os
import sqlite3
import struct
import time
import zlib
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import msgpack
from .log_codec import RecordCodec


SCHEMA = 4


def inflate(data, *, dictionary=None):
    decoder = zlib.decompressobj(-15, zdict=dictionary) if dictionary is not None else zlib.decompressobj()
    raw = decoder.decompress(data, 512*1024**2+1)
    if len(raw) > 512*1024**2 or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid or oversized compressed log record")
    return raw


def pack_array(array, *, compact=False):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    raw = stream.getvalue()
    level = 9 if compact else 3
    best = zlib.compress(raw, level)
    if compact and len(raw)>32768:
        # Store exact bytes; this is an additional codec, not a quantization.
        xz=lzma.compress(raw,preset=9 | lzma.PRESET_EXTREME)
        if len(xz)+1<len(best):best=b'L'+xz
    width = array.dtype.itemsize
    if width > 1 and array.nbytes:
        offset = len(raw)-array.nbytes
        shuffled = np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(-1, width).T.tobytes()
        alternative = b"S"+struct.pack("<II", offset, width)+zlib.compress(raw[:offset]+shuffled, level)
        if len(alternative) < len(best):best=alternative
        if compact and len(raw)>32768:
            alternative=b'T'+struct.pack('<II',offset,width)+lzma.compress(
                raw[:offset]+shuffled,preset=9 | lzma.PRESET_EXTREME)
            if len(alternative)<len(best):best=alternative
    return best


def unpack_array(payload):
    if payload[:1] in (b'S',b'T'):
        offset, width = struct.unpack("<II", payload[1:9])
        raw = lzma.decompress(payload[9:]) if payload[:1]==b'T' else inflate(payload[9:])
        if not 0 < offset < len(raw) or not 1 < width <= len(raw)-offset:
            raise ValueError("Invalid shuffled log array")
        unshuffled = np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(width, -1).T.tobytes()
        raw = raw[:offset]+unshuffled
    else:
        raw = lzma.decompress(payload[1:]) if payload[:1]==b'L' else inflate(payload)
    return np.load(io.BytesIO(raw), allow_pickle=False)


def state_path(path):
    path = Path(path).expanduser().resolve()
    if any(part.casefold() == "old" for part in path.parts):
        raise ValueError("The Old directory is excluded from this application")
    return path


class StateLog:
    def __init__(self, path, existing=False):
        self.path = state_path(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        # WAL/NORMAL preserves committed transactions after process termination
        # without a physical disk flush after every short path. SQLite still
        # synchronizes WAL checkpoints. FULL additionally protects each commit
        # against OS/power failure and remains available explicitly.
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA journal_size_limit=1048576")
        self.db.execute("PRAGMA synchronous="+('FULL' if os.environ.get('SN_SLICER_POWER_LOSS_PROTECTION')=='1' else 'NORMAL'))
        if not existing:
            self.db.executescript("""
            BEGIN;
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE blobs(hash TEXT PRIMARY KEY, data BLOB NOT NULL);
            CREATE TABLE record_structures(id INTEGER PRIMARY KEY, fields BLOB NOT NULL);
            CREATE TABLE record_symbols(id INTEGER PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE event_types(id INTEGER PRIMARY KEY, stage TEXT, level TEXT, message TEXT);
            CREATE TABLE contexts(id INTEGER PRIMARY KEY, hash BLOB UNIQUE, payload BLOB NOT NULL);
            CREATE TABLE event_records(sequence INTEGER PRIMARY KEY, elapsed REAL, utc INTEGER,
                                       type_id INTEGER, context_id INTEGER, payload BLOB NOT NULL);
            CREATE TABLE event_record_blocks(id INTEGER PRIMARY KEY, payload BLOB NOT NULL);
            CREATE VIEW events AS SELECT e.sequence,e.elapsed,t.stage,t.level,t.message,e.payload,e.utc,e.context_id
                                  FROM event_records e JOIN event_types t ON e.type_id=t.id;
            CREATE TABLE state(key TEXT PRIMARY KEY, sequence INTEGER, payload BLOB NOT NULL);
            CREATE TABLE instructions(idx INTEGER PRIMARY KEY, sequence INTEGER);
            CREATE TABLE material(idx INTEGER PRIMARY KEY, sequence INTEGER, payload BLOB NOT NULL);
            CREATE INDEX event_type ON event_records(type_id, sequence);
            CREATE INDEX event_stage ON event_types(stage,id);
            COMMIT;
            """)
            self.db.execute("INSERT INTO metadata VALUES('schema',?)", (str(SCHEMA),))
            self.db.execute("INSERT INTO metadata VALUES('format','\"Sn Slicer dictionary-coded full state log\"')")
        self.schema = int(self.db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone()[0])
        # Existing logs remain appendable; old event rows are read unchanged.
        if self.schema>=4:
            self.db.execute('CREATE TABLE IF NOT EXISTS event_record_blocks(id INTEGER PRIMARY KEY, payload BLOB NOT NULL)')
        self._pending_block=[]
        self.codec = RecordCodec(self.db, writing=True) if self.schema >= 2 else None
        self._event_types = {tuple(row[1:]): row[0] for row in self.db.execute("SELECT id,stage,level,message FROM event_types")} if self.codec else {}
        self._contexts = OrderedDict()
        self._delta_previous = OrderedDict()
        self._run_id = None
        self.db.commit()
        self._last_commit = time.monotonic()
        self._pending = 0
        self._known_arrays = set()
        self.closed = False

    def encode(self, value):
        if type(value) is float:
            return value if isfinite(value) else str(value)
        if isinstance(value, np.ndarray):
            if value.size < 64:
                values = value.tolist()
                if (value.dtype.kind in "biu" or
                        (value.dtype.kind == "f" and value.dtype.itemsize <= 8 and np.isfinite(value).all())):
                    return values
                return self.encode(values)
            array = np.ascontiguousarray(value)
            if array.dtype.hasobject:
                raise ValueError("Object arrays cannot be saved in a state log")
            digest = hashlib.sha256(array.dtype.str.encode()+str(array.shape).encode()+array.tobytes()).hexdigest()
            if digest not in self._known_arrays:
                self.db.execute("INSERT OR IGNORE INTO blobs VALUES(?,?)", (digest, pack_array(array)))
                self._known_arrays.add(digest)
            return {"$array": digest}
        if isinstance(value, np.generic):
            return self.encode(value.item())
        if isinstance(value, float) and not isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {str(k): self.encode(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.encode(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        return value

    def pack(self, value, compress=True):
        encoded = self.encode(value)
        if not self.codec:
            return zlib.compress(json.dumps(encoded, separators=(",", ":"), allow_nan=False).encode(), 9)
        raw = self.codec.pack(encoded)
        return self._compress_record(raw) if compress else raw

    def _compress_record(self, raw):
        if self.schema >= 3 and len(raw) >= 128:
            # 0xc1 is reserved in MessagePack and cannot prefix a valid record.
            packed = b"\xc1"+zlib.compress(raw, 3 if self.schema >= 4 else 9)
            if len(packed) < len(raw):
                return packed
        return raw

    def set_state(self, key, value, sequence=0):
        self.db.execute("INSERT OR REPLACE INTO state VALUES(?,?,?)", (key, sequence, self.pack(value)))

    def append(self, event):
        seq = event["sequence"]
        if self.codec:
            if self._run_id != event.get("run_id", ""):
                self._run_id = event.get("run_id", "")
                self.db.execute("INSERT OR REPLACE INTO metadata VALUES('run_id',?)", (json.dumps(self._run_id),))
            kind = (event["stage"], event["level"], event["message"])
            type_id = self._event_types.get(kind)
            if type_id is None:
                type_id = len(self._event_types)+1; self._event_types[kind] = type_id
                self.db.execute("INSERT INTO event_types VALUES(?,?,?,?)", (type_id, *kind))
            raw_context = self.pack(event.get("context", {}), compress=False)
            context_id = self._contexts.get(raw_context)
            if context_id is None:
                context = self._compress_record(raw_context)
                digest = hashlib.sha256(context).digest()
                row = self.db.execute("SELECT id FROM contexts WHERE hash=?", (digest,)).fetchone()
                context_id = row[0] if row else self.db.execute("INSERT INTO contexts(hash,payload) VALUES(?,?)", (digest, context)).lastrowid
                self._contexts[raw_context] = context_id
                if len(self._contexts) > 8192: self._contexts.popitem(last=False)
            body = {k:v for k,v in event.items() if k not in ("schema", "run_id", "sequence", "elapsed", "utc", "stage", "level", "message", "context")}
            if event["stage"] == "instruction" and "instruction" in body.get("visual", {}):
                # Visual and data instructions are the same record. Store one.
                body["visual"] = {k:v for k,v in body["visual"].items() if k != "instruction"}
                body["visual"]["$instruction"] = True
            utc = None
            if event.get("utc"):
                elapsed = datetime.fromisoformat(event["utc"])-datetime(1970,1,1,tzinfo=timezone.utc)
                utc = (elapsed.days*86400+elapsed.seconds)*1000000+elapsed.microseconds
            raw = self.pack(body, compress=False)
            payload = b"F"+raw
            if self.schema < 4:
                # Older journals use independently compressed/linked payloads.
                # Preserve their on-disk encoding exactly when appending.
                delta_key = type_id if self.schema >= 3 else (type_id, context_id)
                previous = self._delta_previous.get(delta_key)
                depth = 0
                if previous and previous[2] < 31 and len(previous[1]) == len(raw):
                    changed = np.flatnonzero(np.frombuffer(previous[1], dtype=np.uint8) != np.frombuffer(raw, dtype=np.uint8))
                    runs = np.split(changed, np.flatnonzero(np.diff(changed) > 4)+1) if len(changed) else []
                    edits = [(int(run[0]), raw[int(run[0]):int(run[-1])+1]) for run in runs]
                    delta = b"D"+msgpack.packb([previous[0], len(raw), edits], use_bin_type=True)
                    if len(delta) < len(payload)*.85:
                        payload = delta; depth = previous[2]+1
                if self.schema >= 3 and len(raw) >= 80:
                    compressed = b"Z"+zlib.compress(raw, 9)
                    if len(compressed) < len(payload):
                        payload, depth = compressed, 0
                    if previous and previous[2] < 31:
                        compressor = zlib.compressobj(9, wbits=-15, zdict=previous[1][-32768:])
                        encoded = compressor.compress(raw)+compressor.flush()
                        candidate = b"P"+msgpack.packb([previous[0], encoded], use_bin_type=True)
                        if len(candidate) < len(payload):
                            payload, depth = candidate, previous[2]+1
                self._delta_previous[delta_key] = (seq, raw, depth)
                self._delta_previous.move_to_end(delta_key)
                if len(self._delta_previous) > 1024: self._delta_previous.popitem(last=False)
            # In schema 4, cross-record byte deltas or per-event zlib-9 would
            # re-compress the same information thousands of times and impede
            # independent random event access. Leave individual exact MessagePack
            # records raw, then compress the whole 256-event block once.
            # This needs no delta-chain reconstruction during random reads.
            if self.schema>=4:
                self._pending_block.append((seq,event['elapsed'],utc,type_id,context_id,payload))
                if len(self._pending_block)>=256:self._flush_event_block()
            else:
                self.db.execute("INSERT INTO event_records VALUES(?,?,?,?,?,?)", (seq, event["elapsed"], utc, type_id, context_id, payload))
        else:
            self.db.execute("INSERT INTO events VALUES(?,?,?,?,?,?)", (seq, event["elapsed"], event["stage"], event["level"], event["message"], self.pack(event)))
            self.set_state("current_evaluation", {"sequence": seq, "stage": event["stage"], "context": event["context"]}, seq)
        if event["stage"] == "instruction":
            instruction = event["data"]["instruction"]
            if self.codec:
                self.db.execute("INSERT INTO instructions VALUES(?,?)", (event["data"]["index"], seq))
            else:
                self.db.execute("INSERT INTO instructions VALUES(?,?,?)", (event["data"]["index"], seq, self.pack(instruction)))
            self.set_state("motion", instruction, seq)
        elif event["stage"] == "instruction_cycle":
            from .instruction_blocks import last_record
            data = event['data']
            count = len(data['block']['template'])*data['block']['copies']
            self.db.executemany('INSERT INTO instructions VALUES(?,?)',
                                ((data['start_index']+i, seq) for i in range(count)))
            self.set_state('motion', last_record(data['block']), seq)
        if event["stage"] in ("failure", "complete"):
            self.set_state("result", event, seq)
        self._pending += 1
        # Durability is required at accepted path/cycle boundaries, not after
        # every few debug sweeps inside an unfinished path. FULL-sync commits
        # dominated real runs on Windows. Bound diagnostic buffering by time
        # and event count; never defer a recoverable boundary or a final result.
        if self._pending >= 4096 or time.monotonic()-self._last_commit > 2. or event["stage"] in ("failure", "complete", "tetrahedralize", "machine", "chunks", "rotation_field", "deformation", "strategy", "resume_checkpoint"):
            self.flush()

    def material(self, index, value, sequence):
        self.db.execute("INSERT INTO material VALUES(?,?,?)", (index, sequence, self.pack(value)))

    def _flush_event_block(self):
        """Group adjacent losslessly encoded records before strong compression.

        Retain each original sequence, type, context and timestamp row for the
        existing SQL/GUIs, but avoid paying for a separately compressed payload
        and its SQLite cell overhead on every solver iteration.
        """
        records=self._pending_block
        if not records:return
        bodies=[row[-1] for row in records]
        plain=msgpack.packb(bodies,use_bin_type=True)
        # This runs synchronously inside the planner. Compact snapshots can
        # still use expensive compression for large geometry arrays.
        payload = b'Z'+zlib.compress(plain, 3)
        block=self.db.execute('INSERT INTO event_record_blocks(payload) VALUES(?)',(payload,)).lastrowid
        self.db.executemany('INSERT INTO event_records VALUES(?,?,?,?,?,?)',
            ((seq,elapsed,utc,typ,ctx,b'B'+struct.pack('<QH',block,i))
             for i,(seq,elapsed,utc,typ,ctx,_) in enumerate(records)))
        records.clear()

    def flush(self):
        self._flush_event_block()
        self.db.commit(); self._last_commit = time.monotonic(); self._pending = 0

    def save(self, target):
        target = state_path(target)
        if target == self.path:
            self.flush(); return target
        temporary = target.with_name(target.name+".tmp")
        self.flush()
        with closing(sqlite3.connect(temporary)) as destination:
            self.db.backup(destination)
            destination.execute('PRAGMA journal_mode=DELETE')
        temporary.replace(target)
        return target

    def close(self):
        if not self.closed:
            try:
                self.flush()
            finally:
                self.db.close(); self.closed = True

    def abort(self):
        if not self.closed:
            try:
                self.db.rollback()
            finally:
                self.db.close(); self.closed = True


class StateReader:
    def __init__(self, path, recover=False):
        self.path = state_path(path)
        if recover and any(self.path.with_name(self.path.name+suffix).is_file() for suffix in ('-journal','-wal')):
            # Let SQLite recover any journal/WAL and recreate its shared-memory
            # index before a read-only connection. Never create a missing DB.
            with closing(sqlite3.connect(self.path.as_uri()+"?mode=rw", uri=True)) as connection:
                connection.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
        self.db = sqlite3.connect(self.path.as_uri()+"?mode=ro", uri=True, timeout=.05)
        self.db.execute("PRAGMA query_only=ON")
        schema = self.db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone()
        if schema not in (("1",), ("2",), ("3",), (str(SCHEMA),)):
            self.db.close(); raise ValueError("Unsupported state-log schema")
        self.schema = int(schema[0])
        self.codec = RecordCodec(self.db) if self.schema >= 2 else None
        self._contexts = OrderedDict()
        self._raw_events = OrderedDict()
        self._event_blocks=OrderedDict()
        row = self.db.execute("SELECT value FROM metadata WHERE key='run_id'").fetchone()
        self.run_id = json.loads(row[0]) if row else ""

    def decode(self, value):
        if isinstance(value, dict) and set(value) == {"$array"}:
            row = self.db.execute("SELECT data FROM blobs WHERE hash=?", (value["$array"],)).fetchone()
            if row is None:
                raise ValueError("State log references a missing array")
            return unpack_array(row[0])
        if isinstance(value, dict):
            return {k: self.decode(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.decode(v) for v in value]
        return value

    def unpack(self, payload, arrays=True):
        if self.codec and payload[:1] == b"\xc1":
            payload = inflate(payload[1:])
        value = self.codec.unpack(payload) if self.codec else json.loads(zlib.decompress(payload))
        return self.decode(value) if arrays else value

    def state(self, key, default=None):
        if key == "current_evaluation" and self.codec:
            row = self.db.execute("SELECT max(sequence) FROM event_records").fetchone()
            if row and row[0] is not None:
                event = self.event(row[0], arrays=False)
                return {k:event[k] for k in ("sequence", "stage", "context")}
            return default
        row = self.db.execute("SELECT payload FROM state WHERE key=?", (key,)).fetchone()
        return self.unpack(row[0]) if row else default

    def event(self, sequence, arrays=True):
        if self.codec:
            row = self.db.execute("SELECT sequence,elapsed,stage,level,message,payload,utc,context_id FROM events WHERE sequence=?", (sequence,)).fetchone()
            if row is None: raise IndexError(sequence)
            context_id = row[7]
            if context_id not in self._contexts:
                value = self.db.execute("SELECT payload FROM contexts WHERE id=?", (context_id,)).fetchone()
                if value is None: raise ValueError("Missing evaluation context")
                self._contexts[context_id] = self.unpack(value[0], arrays=False)
                if len(self._contexts) > 64: self._contexts.popitem(last=False)
            context = self._contexts[context_id]
            event = dict(zip(("sequence", "elapsed", "stage", "level", "message"), row[:5]))
            event.update(schema=1, run_id=self.run_id, context=self.decode(context) if arrays else context)
            if row[6] is not None:
                event["utc"] = (datetime(1970,1,1,tzinfo=timezone.utc)+timedelta(microseconds=row[6])).isoformat()
            event.update(self.unpack(self.event_body(sequence, row[5]), arrays))
            if event.get("visual", {}).pop("$instruction", False):
                event["visual"]["instruction"] = event["data"]["instruction"]
            return event
        row = self.db.execute("SELECT payload FROM events WHERE sequence=?", (sequence,)).fetchone()
        if row is None:
            raise IndexError(sequence)
        return self.unpack(row[0], arrays)

    def event_body(self, sequence, payload=None, depth=0):
        if sequence in self._raw_events:
            self._raw_events.move_to_end(sequence)
            return self._raw_events[sequence]
        if depth > 31: raise ValueError("Log delta chain exceeds checkpoint limit")
        if payload is None:
            row = self.db.execute("SELECT payload FROM event_records WHERE sequence=?", (sequence,)).fetchone()
            if row is None: raise ValueError("Missing log delta base")
            payload = row[0]
        if payload[:1] == b'B':
            if len(payload)!=11:raise ValueError('Malformed compressed event-block reference')
            block,index=struct.unpack('<QH',payload[1:])
            if block not in self._event_blocks:
                row=self.db.execute('SELECT payload FROM event_record_blocks WHERE id=?',(block,)).fetchone()
                if row is None:raise ValueError('Missing compressed event block')
                content=row[0]
                if content[:1]==b'L':decoded=lzma.decompress(content[1:])
                elif content[:1]==b'Z':decoded=inflate(content[1:])
                else:raise ValueError('Unknown compressed event-block codec')
                self._event_blocks[block]=msgpack.unpackb(decoded,raw=False)
                if len(self._event_blocks)>12:self._event_blocks.popitem(last=False)
            records=self._event_blocks[block]
            if index>=len(records):raise ValueError('Invalid event-block offset')
            payload=records[index]
        if payload[:1] == b"D":
            base, length, edits = msgpack.unpackb(payload[1:], raw=False)
            if not isinstance(base, int) or base >= sequence: raise ValueError("Invalid log delta reference")
            raw = bytearray(self.event_body(base, depth=depth+1))
            if len(raw) != length: raise ValueError("Log delta length mismatch")
            for offset, data in edits:
                if offset < 0 or offset+len(data) > length: raise ValueError("Log delta range outside record")
                raw[offset:offset+len(data)] = data
            raw = bytes(raw)
        elif payload[:1] == b"P":
            base, encoded = msgpack.unpackb(payload[1:], raw=False)
            if not isinstance(base, int) or base >= sequence:
                raise ValueError("Invalid log dictionary reference")
            dictionary = self.event_body(base, depth=depth+1)[-32768:]
            raw = inflate(encoded, dictionary=dictionary)
        elif payload[:1] == b"Z":
            raw = inflate(payload[1:])
        else:
            raw = payload[1:] if payload[:1] == b"F" else payload
        self._raw_events[sequence] = raw
        if len(self._raw_events) > 128: self._raw_events.popitem(last=False)
        return raw

    def event_data(self, sequence):
        """Read a stage and its required data without loading display and solver arrays."""
        if not self.codec:
            event = self.event(sequence, arrays=False)
            return event["stage"], self.decode(event["data"])
        row = self.db.execute("SELECT stage,payload FROM events WHERE sequence=?", (sequence,)).fetchone()
        if row is None:
            raise IndexError(sequence)
        stage, payload = row
        data = self.unpack(self.event_body(sequence, payload), arrays=False)["data"]
        return stage, self.decode(data)

    def instructions(self, *, include_event=False):
        if self.codec:
            previous, block = None, None
            for row in self.db.execute("SELECT sequence FROM instructions ORDER BY idx"):
                if row[0] != previous:
                    if include_event:
                        event = self.event(row[0])
                        stage, data = event["stage"], event["data"]
                    else:
                        stage, data = self.event_data(row[0])
                    previous = row[0]
                    if stage == 'instruction_cycle':
                        from .instruction_blocks import records
                        block = iter(records(data['block']))
                    else:
                        block = iter((data['instruction'],))
                command = next(block)
                yield (command, event) if include_event else command
            return
        for sequence, payload in self.db.execute("SELECT sequence,payload FROM instructions ORDER BY idx"):
            command = self.unpack(payload)
            yield (command, self.event(sequence)) if include_event else command

    def close(self):
        self.db.close()


class ArchivedState:
    """Save a viewed log with current UI state without changing the source."""
    def __init__(self, path):
        self.state_path = state_path(path)

    def save_snapshot(self, target, gui_state=None):
        target = state_path(target)
        if target == self.state_path:
            writer = StateLog(target, existing=True)
            try:
                if gui_state is not None: writer.set_state("interface", gui_state)
            finally:
                writer.flush();writer.db.execute('PRAGMA journal_mode=DELETE')
                writer.close()
            return target
        temporary = target.with_name(target.name+".tmp")
        reader = StateReader(self.state_path)
        if reader.schema < SCHEMA:
            reader.close()
            return compact_log(self.state_path, target, gui_state)
        try:
            with closing(sqlite3.connect(temporary)) as destination:
                reader.db.backup(destination)
        finally:
            reader.close()
        writer = StateLog(temporary, existing=True)
        try:
            if gui_state is not None: writer.set_state("interface", gui_state)
        finally:
            writer.flush();writer.db.execute('PRAGMA journal_mode=DELETE')
            writer.close()
        temporary.replace(target)
        return target


def compact_log(source, target, gui_state=None, progress=None):
    """Stream a log into the current format, preserving every row.

    Source is read-only. Large arrays are converted one at a time. The
    target is published only after counts and database integrity are checked.
    """
    source, target = state_path(source), state_path(target)
    if source == target:
        raise ValueError("Choose a different filename for the compact copy")
    temporary = target.with_name(target.name+".compact.tmp")
    if temporary.exists():
        raise ValueError("A previous compact-copy temporary file exists: "+str(temporary))
    reader, writer = StateReader(source), None
    try:
        writer = StateLog(temporary)
        for digest, payload in reader.db.execute("SELECT hash,data FROM blobs"):
            compressed = pack_array(unpack_array(payload), compact=True)
            writer.db.execute("INSERT INTO blobs VALUES(?,?)", (digest, min((payload, compressed), key=len)))
        total = reader.db.execute("SELECT count(*) FROM events").fetchone()[0]
        for count, (sequence,) in enumerate(reader.db.execute("SELECT sequence FROM events ORDER BY sequence"), 1):
            writer.append(reader.event(sequence, arrays=False))
            if progress and count % 10000 == 0: progress(count, total)
        for key, sequence, payload in reader.db.execute("SELECT key,sequence,payload FROM state"):
            if key != "current_evaluation": writer.set_state(key, reader.unpack(payload, arrays=False), sequence)
        for index, sequence, payload in reader.db.execute("SELECT idx,sequence,payload FROM material"):
            writer.material(index, reader.unpack(payload, arrays=False), sequence)
        if gui_state is not None: writer.set_state("interface", gui_state)
        # Schema 4 buffers the final partial event block outside SQLite.
        # Count rows only after those records are included in the database.
        writer.flush()
        for table in ("events", "instructions", "material", "blobs"):
            if reader.db.execute("SELECT count(*) FROM "+table).fetchone()[0] != writer.db.execute("SELECT count(*) FROM "+table).fetchone()[0]:
                raise ValueError("Compact log failed record-count verification: "+table)
        if writer.db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Compact log failed database integrity verification")
        writer.db.execute('PRAGMA journal_mode=DELETE')
        writer.close(); reader.close(); temporary.replace(target)
        return target
    except BaseException:
        if writer is not None and not writer.closed: writer.abort()
        reader.close()
        if temporary.exists(): temporary.unlink()
        raise
