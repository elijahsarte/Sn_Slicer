"""One-file, streaming, inspectable state logs. SQLite + JSON/NumPy; no pickle.

Large arrays are compressed and content-addressed, so field data is stored once
instead of being copied into every evaluation. The live file is checkpointed in
small transactions; save() creates a consistent single-file database backup.
"""
from __future__ import annotations

import hashlib
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import io
import lzma
import json
from math import isfinite
from itertools import chain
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
from .log_codec import RecordCodec, PlainNumeric
from .performance import timed


SCHEMA = 4
_EPOCH_UTC=datetime(1970,1,1,tzinfo=timezone.utc)
BLOCK_BYTES = 4 * 1024**2
EVENT_HEADER = frozenset(("schema", "run_id", "sequence", "elapsed", "utc", "stage", "level", "message", "context"))
COMMIT_STAGES = frozenset(("failure", "complete", "tetrahedralize", "machine", "chunks", "rotation_field", "deformation", "strategy", "resume_checkpoint"))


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
    width = array.dtype.itemsize
    # Large live arrays used to be fully compressed twice merely to select
    # byte order. Estimate the winner using three bounded pilot samples and
    # compress the complete data once. Explicit compact export still tries
    # every original codec; the live journal remains lossless in both modes.
    if not compact and width > 1 and array.nbytes >= 256*1024:
        offset = len(raw)-array.nbytes
        rows = np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(-1, width)
        count = max(1, 16384//width)
        sample = np.concatenate((rows[:count], rows[len(rows)//2:len(rows)//2+count], rows[-count:]))
        plain_size = len(zlib.compress(sample.tobytes(), level))
        shuffle_size = len(zlib.compress(sample.T.tobytes(), level))
        if shuffle_size+9 < plain_size:
            return b'S'+struct.pack('<II', offset, width)+zlib.compress(raw[:offset]+rows.T.tobytes(), level)
        return zlib.compress(raw, level)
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
    def __init__(self, path, existing=False, *, compact_records=False):
        self.path = state_path(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        # WAL/NORMAL preserves committed transactions after process termination
        # without a physical disk flush after every short path. SQLite still
        # synchronizes WAL checkpoints. FULL additionally protects each commit
        # against OS/power failure and remains available explicitly.
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA journal_size_limit=33554432")  # reuse WAL allocation; same checkpoint/durability policy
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
        self._native_live=self.schema>=4 and not compact_records
        # Existing logs remain appendable; old event rows are read unchanged.
        if self.schema>=4:
            self.db.execute('CREATE TABLE IF NOT EXISTS event_record_blocks(id INTEGER PRIMARY KEY, payload BLOB NOT NULL)')
        self._pending_block=[]
        self._pending_block_bytes=0
        self._pending_motion=None
        self._native_packer=msgpack.Packer(use_bin_type=True)
        self._last_context_input=None
        self._last_context_id=None
        self._compression_executor=None
        self._compression_job=None
        self._compression_stats={'blocks':0,'async_blocks':0,'uncompressed_bytes':0,'compressed_bytes':0,'compression_wall_s':0.,'producer_wait_s':0.,'commit_count':0,'commit_wall_s':0.}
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

    def _array_value(self, value):
        if value.size < 64:
            return value.tolist()
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise ValueError("Object arrays cannot be saved in a state log")
        digest_state = hashlib.sha256(array.dtype.str.encode()+str(array.shape).encode())
        digest_state.update(memoryview(array.ravel().view(np.uint8)))
        digest = digest_state.hexdigest()
        if digest not in self._known_arrays:
            self.db.execute("INSERT OR IGNORE INTO blobs VALUES(?,?)", (digest, pack_array(array)))
            self._known_arrays.add(digest)
        return {"$array": digest}

    def _normalize_leaf(self, value):
        if isinstance(value, np.ndarray):
            if value.size < 64 and (value.dtype.kind in 'biu' or
                    (value.dtype.kind == 'f' and value.dtype.itemsize <= 8 and np.isfinite(value).all())):
                return PlainNumeric(value.tolist())
            return self._array_value(value)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, float) and not isfinite(value):
            return str(value)
        if isinstance(value, Path):
            return str(value)
        return value

    def encode(self, value):
        kind = type(value)
        if kind is float:
            return value if isfinite(value) else str(value)
        if kind is int or kind is str or kind is bool or value is None:
            return value
        if kind is dict:
            return {str(k): self.encode(v) for k, v in value.items()}
        if kind is list or kind is tuple:
            return [self.encode(v) for v in value]
        if isinstance(value, np.ndarray):
            return self.encode(self._array_value(value))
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
        if not self.codec:
            return zlib.compress(json.dumps(self.encode(value), separators=(",", ":"), allow_nan=False).encode(), 9)
        # Normalize NumPy values and dictionary-code in one traversal. The
        # legacy two-pass encode remains available for schema-1 and callers.
        raw = self.codec.pack(value, normalize=self._normalize_leaf)
        return self._compress_record(raw) if compress else raw

    def _native_record(self, value):
        """One native MessagePack pass, without nested extension envelopes.
        Schema-4 readers already understand native maps. Per-record array
        alias reuse is safe during synchronous encoding; large arrays retain
        their exact content-addressed blob representation.
        """
        return self._native_packer.pack(self._normalize_native(value, {}))

    def _normalize_native(self, v, memo):
        t=type(v)
        if t is float: return v if isfinite(v) else str(v)
        if t is int or t is str or t is bool or t is bytes or v is None: return v
        if t is dict: return {str(k):self._normalize_native(x,memo) for k,x in v.items()}
        if t is list or t is tuple:
            # The in-process wire encoder already materializes short numeric
            # vectors as lists. Avoid recursively visiting every plain scalar.
            # Non-finite floats, subclasses, and nested values take the old path.
            if len(v):
                first=type(v[0])
                if ((first is float and all(type(x) is float for x in v) and all(map(isfinite,v)))
                        or (first is int and all(type(x) is int for x in v))):
                    return v if t is list else list(v)
            return [self._normalize_native(x,memo) for x in v]
        if isinstance(v,np.ndarray):
            key=id(v)
            if key in memo: return memo[key][1]
            if v.size >= 64: result=self._array_value(v)
            else:
                result=v.tolist()
                kind=v.dtype.kind
                finite=False
                if kind=='f' and v.dtype.itemsize<=8:
                    # For short solver vectors the NumPy ufunc dispatch and
                    # reduction cost more than checking the already-made list.
                    if v.ndim==1: finite=all(map(isfinite,result))
                    elif v.ndim==2: finite=all(map(isfinite,chain.from_iterable(result)))
                    else: finite=np.isfinite(v).all()
                if not (kind in 'biu' or finite):
                    result=self._normalize_native(result,memo)
            memo[key]=(v,result)
            return result
        if isinstance(v,np.generic):
            item=v.item()
            if type(item) is t: return item
            return self._normalize_native(item,memo)
        if isinstance(v,Path): return str(v)
        if isinstance(v,dict): return {str(k):self._normalize_native(x,memo) for k,x in v.items()}
        if isinstance(v,(list,tuple)): return [self._normalize_native(x,memo) for x in v]
        if isinstance(v,float) and not isfinite(v): return str(v)
        return v

    def _context_id(self, value):
        # Native bytes are an exact fingerprint (including signed zero and
        # float/int type), not object identity. Mutations cannot go unnoticed.
        fingerprint=None
        if self._native_live:
            try: fingerprint=self._native_packer.pack(value)
            except (TypeError,ValueError,OverflowError): pass
            if fingerprint is not None and fingerprint==self._last_context_input:
                return self._last_context_id
        raw=self._native_record(value) if self._native_live else self.pack(value,compress=False)
        index=self._contexts.get(raw)
        if index is None:
            context=self._compress_record(raw)
            digest=hashlib.sha256(context).digest()
            row=self.db.execute("SELECT id FROM contexts WHERE hash=?",(digest,)).fetchone()
            index=row[0] if row else self.db.execute("INSERT INTO contexts(hash,payload) VALUES(?,?)",(digest,context)).lastrowid
            self._contexts[raw]=index
            if len(self._contexts)>8192:self._contexts.popitem(last=False)
        self._last_context_input=fingerprint
        self._last_context_id=index
        return index

    def _compress_record(self, raw):
        if self.schema >= 3 and len(raw) >= 128:
            # 0xc1 is reserved in MessagePack and cannot prefix a valid record.
            packed = b"\xc1"+zlib.compress(raw, 3 if self.schema >= 4 else 9)
            if len(packed) < len(raw):
                return packed
        return raw

    def _live_state_payload(self, raw):
        # Short state/material cells gain little from individual compression;
        # bulk event blocks still compress every record as before.
        return self._compress_record(raw) if len(raw)>=512 else raw

    def set_state(self, key, value, sequence=0):
        if key == 'motion': self._pending_motion=None
        payload=self._live_state_payload(self._native_record(value)) if self._native_live else self.pack(value)
        self.db.execute("INSERT OR REPLACE INTO state VALUES(?,?,?)", (key, sequence, payload))

    def _record_motion(self, value, sequence, raw=None):
        if not self._native_live:
            self.set_state('motion',value,sequence)
        else:
            # Snapshot bytes now; only the latest row is visible at commit.
            self._pending_motion=(sequence,self._native_record(value) if raw is None else raw)

    @timed("logging.state_event")
    def append(self, event):
        seq = event["sequence"]
        motion_raw=None
        if self.codec:
            if self._run_id != event.get("run_id", ""):
                self._run_id = event.get("run_id", "")
                self.db.execute("INSERT OR REPLACE INTO metadata VALUES('run_id',?)", (json.dumps(self._run_id),))
            kind = (event["stage"], event["level"], event["message"])
            type_id = self._event_types.get(kind)
            if type_id is None:
                type_id = len(self._event_types)+1; self._event_types[kind] = type_id
                self.db.execute("INSERT INTO event_types VALUES(?,?,?,?)", (type_id, *kind))
            context_id = self._context_id(event.get("context", {}))
            body = {k:v for k,v in event.items() if k not in EVENT_HEADER}
            if event["stage"] == "instruction" and "instruction" in body.get("visual", {}):
                # Visual and data instructions are the same record. Store one.
                body["visual"] = {k:v for k,v in body["visual"].items() if k != "instruction"}
                body["visual"]["$instruction"] = True
            utc = None
            if event.get("utc"):
                elapsed = datetime.fromisoformat(event["utc"])-_EPOCH_UTC
                utc = (elapsed.days*86400+elapsed.seconds)*1000000+elapsed.microseconds
            if self._native_live:
                normalized=self._normalize_native(body,{})
                raw=self._native_packer.pack(normalized)
                if event['stage']=='instruction':
                    motion_raw=self._native_packer.pack(normalized['data']['instruction'])
            else:raw=self.pack(body,compress=False)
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
                if self._pending_block and self._pending_block_bytes+len(payload)>BLOCK_BYTES: self._flush_event_block()
                self._pending_block.append((seq,event['elapsed'],utc,type_id,context_id,payload))
                self._pending_block_bytes+=len(payload)
                if len(self._pending_block)>=256 or self._pending_block_bytes>=BLOCK_BYTES:self._flush_event_block()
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
            self._record_motion(instruction, seq, motion_raw)
        elif event["stage"] == "instruction_cycle":
            from .instruction_blocks import last_record
            data = event['data']
            count = len(data['block']['template'])*data['block']['copies']
            self.db.executemany('INSERT INTO instructions VALUES(?,?)',
                                ((data['start_index']+i, seq) for i in range(count)))
            self._record_motion(last_record(data['block']), seq)
        if event["stage"] in ("failure", "complete"):
            self.set_state("result", event, seq)
        self._pending += 1
        # Durability is required at accepted path/cycle boundaries, not after
        # every few debug sweeps inside an unfinished path. FULL-sync commits
        # dominated real runs on Windows. Bound diagnostic buffering by time
        # and event count; never defer a recoverable boundary or a final result.
        if self._pending >= 4096 or time.monotonic()-self._last_commit > 2. or event["stage"] in COMMIT_STAGES:
            self.flush()

    def material(self, index, value, sequence):
        payload=self._live_state_payload(self._native_record(value)) if self._native_live else self.pack(value)
        self.db.execute("INSERT INTO material VALUES(?,?,?)", (index, sequence, payload))

    @timed("logging.block_write")
    def _flush_event_block(self):
        """Group adjacent losslessly encoded records before strong compression.

        Retain each original sequence, type, context and timestamp row for the
        existing SQL/GUIs, but avoid paying for a separately compressed payload
        and its SQLite cell overhead on every solver iteration.
        """
        records=self._pending_block
        if not records:return
        # Exactly one block may be in flight. The worker receives immutable
        # bytes and never touches SQLite, mutable planner objects or metadata.
        self._drain_compression()
        plain=msgpack.packb([row[-1] for row in records],use_bin_type=True)
        self._pending_block=[]
        self._pending_block_bytes=0
        if self._native_live and not getattr(self,'_background_owner',False) and 64*1024<=len(plain)<=BLOCK_BYTES:
            if self._compression_executor is None:
                self._compression_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='snlog-compress')
            self._compression_job=(records,len(plain),self._compression_executor.submit(self._compress_block,plain,1))
        else:
            compressed,elapsed=self._compress_block(plain,1 if self._native_live else 3)
            self._write_block(records,compressed,len(plain),elapsed,False)

    @staticmethod
    def _compress_block(plain, level):
        started=time.perf_counter()
        compressed=zlib.compress(plain,level)
        return compressed,time.perf_counter()-started

    def logging_statistics(self):
        """Completed storage work; async wall overlaps the planner's time."""
        return {**self._compression_stats,'pending_events':len(self._pending_block)+(len(self._compression_job[0]) if self._compression_job else 0),
                'pending_transaction_events':self._pending,'block_byte_limit':BLOCK_BYTES}

    def _write_block(self, records, compressed, raw_bytes, elapsed, asynchronous):
        block=self.db.execute('INSERT INTO event_record_blocks(payload) VALUES(?)',(b'Z'+compressed,)).lastrowid
        self.db.executemany('INSERT INTO event_records VALUES(?,?,?,?,?,?)',
            ((seq,elapsed,utc,typ,ctx,b'B'+struct.pack('<QH',block,i))
             for i,(seq,elapsed,utc,typ,ctx,_) in enumerate(records)))
        stats=self._compression_stats
        stats['blocks']+=1; stats['async_blocks']+=int(asynchronous)
        stats['uncompressed_bytes']+=raw_bytes; stats['compressed_bytes']+=len(compressed)+1
        stats['compression_wall_s']+=elapsed

    def _drain_compression(self):
        if self._compression_job is not None:
            records,raw_bytes,future=self._compression_job
            started=time.perf_counter()
            compressed,elapsed=future.result()
            self._compression_stats['producer_wait_s']+=time.perf_counter()-started
            self._write_block(records,compressed,raw_bytes,elapsed,True)
            self._compression_job=None

    def _stop_compression(self):
        if self._compression_executor is not None:
            self._compression_executor.shutdown(wait=True,cancel_futures=True)
            self._compression_executor=None
        self._compression_job=None

    @timed("logging.commit")
    def flush(self):
        self._flush_event_block()
        self._drain_compression()
        if self._pending_motion is not None:
            sequence,raw=self._pending_motion
            self.db.execute("INSERT OR REPLACE INTO state VALUES(?,?,?)", ("motion", sequence, self._live_state_payload(raw)))
            self._pending_motion=None
        started=time.perf_counter();self.db.commit()
        self._compression_stats['commit_count']+=1;self._compression_stats['commit_wall_s']+=time.perf_counter()-started
        self._last_commit = time.monotonic(); self._pending = 0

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
                self._stop_compression(); self.db.close(); self.closed = True

    def abort(self):
        if not self.closed:
            try:
                self.db.rollback()
            finally:
                self._stop_compression(); self.db.close(); self.closed = True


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
            return self._structured_event(row, arrays=arrays)
        row = self.db.execute("SELECT payload FROM events WHERE sequence=?", (sequence,)).fetchone()
        if row is None:
            raise IndexError(sequence)
        return self.unpack(row[0], arrays)

    def _structured_event(self, row, *, arrays=True, include_math=True):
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
        body = self.unpack(self.event_body(row[0], row[5]), arrays=False)
        if not include_math:
            body.pop("math", None)
        event.update(self.decode(body) if arrays else body)
        if event.get("visual", {}).pop("$instruction", False):
            event["visual"]["instruction"] = event["data"]["instruction"]
        return event

    def replay_events(self, *, log_math=False, instruction_math=False):
        selected = """WHERE level!='DEBUG' OR stage IN ('collision','prepared_path','resume_checkpoint','resume_edge_checkpoint','resume_path_state')
                      ORDER BY sequence"""
        if self.codec:
            columns = "sequence,elapsed,stage,level,message,payload,utc,context_id"
            for row in self.db.execute(f"SELECT {columns} FROM events {selected}"):
                yield self._structured_event(row, include_math=log_math or (instruction_math and row[2] == "instruction"))
        else:
            for stage, payload in self.db.execute(f"SELECT stage,payload FROM events {selected}"):
                event = self.unpack(payload, arrays=False)
                if not log_math and not (instruction_math and stage == "instruction"):
                    event.pop("math", None)
                yield self.decode(event)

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

    def instruction_at(self,index):
        """Primary-key seek; translated recipes need only one template row."""
        if not isinstance(index,int) or index<0:raise IndexError(index)
        if self.codec:
            row=self.db.execute('SELECT sequence FROM instructions WHERE idx=?',(index,)).fetchone()
            if row is None:raise IndexError(index)
            stage,data=self.event_data(row[0])
            if stage=='instruction_cycle':
                from .instruction_blocks import record_at
                return record_at(data['block'],index-data['start_index'])
            return data['instruction']
        row=self.db.execute('SELECT payload FROM instructions WHERE idx=?',(index,)).fetchone()
        if row is None:raise IndexError(index)
        return self.unpack(row[0])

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
        writer = StateLog(temporary, compact_records=True)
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


def trace_instruction_at(reader, sequence, event=None):
    """Associate evaluations with the next commit, including the first cycle row."""
    row = reader.db.execute(
        'SELECT idx FROM instructions WHERE sequence>=? ORDER BY idx LIMIT 1',
        (int(sequence),)).fetchone()
    if row is not None:
        return int(row[0])
    return int(reader.db.execute('SELECT COALESCE(MAX(idx),-1)+1 FROM instructions').fetchone()[0])


def algorithm_trace_window(reader, sequence, instruction, *, previous=10, start_instruction=None,
                           limit=50000):
    """Group adjacent recorded stages in a bounded, inclusive instruction window."""
    end = int(instruction)
    start = max(0, end-int(previous)) if start_instruction is None else int(start_instruction)
    if not 0 <= start <= end or limit < 1:
        raise ValueError('Invalid trace range')
    # Several translated instructions may have the same commit sequence.
    # Include that single logged event even for a window starting mid-cycle.
    first = reader.db.execute('SELECT sequence FROM instructions WHERE idx=?', (start,)).fetchone()
    until = int(sequence)
    boundary = min(until, int(first[0])) if first else until
    prior = reader.db.execute('SELECT sequence FROM instructions WHERE idx<? AND sequence<? '
                              'ORDER BY idx DESC LIMIT 1', (start, boundary)).fetchone()
    after = int(prior[0]) if prior else -1
    rows = reader.db.execute(
        'SELECT sequence,elapsed,stage,level,message FROM events WHERE sequence>? AND sequence<=? '
        'ORDER BY sequence DESC LIMIT ?', (after, until, int(limit)+1)).fetchall()
    truncated = len(rows) > limit
    if truncated:
        after = int(rows.pop()[0])
    groups = []
    for seq, elapsed, stage, level, message in reversed(rows):
        if not groups or groups[-1]['phase'] != stage or groups[-1]['level'] != level:
            groups.append(dict(phase=stage, level=level, count=0, first_sequence=seq,
                               first_elapsed=elapsed, first_message=message))
        group = groups[-1]
        group.update(count=group['count']+1, last_sequence=seq, last_elapsed=elapsed,
                     last_message=message)
    return dict(groups=groups, start_instruction=start, end_instruction=end,
                after_sequence=after, end_sequence=until, truncated=truncated)
