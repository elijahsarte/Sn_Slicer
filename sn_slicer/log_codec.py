"""Lossless, dictionary-coded diagnostic language; no executable payloads.

Record structures and repeated strings are defined once per database. Values
use MessagePack integers and IEEE float64, without decimal rounding. This is
encoding of the log language, independent of optional array compression.
"""
from collections import OrderedDict
from math import isfinite

import msgpack


class PlainNumeric:
    """Internal marker: exact native numeric values need no symbol encoding."""
    __slots__ = ('value',)
    def __init__(self, value):
        self.value = value


class RecordCodec:
    def __init__(self, db, writing=False):
        self.db, self.writing = db, writing
        self.structures, self.symbols = {}, {}
        self.read_structures, self.read_symbols = {}, OrderedDict()
        self._symbol_payloads = {}
        if writing:
            self.structures = {tuple(msgpack.unpackb(payload, raw=False)): i for i, payload in db.execute("SELECT id,fields FROM record_structures")}
            self.symbols = {value: i for i, value in db.execute("SELECT id,value FROM record_symbols")}

    def encode(self, value, normalize=None):
        kind = type(value)
        if kind is float:
            if normalize is None or isfinite(value):
                return value
            value = str(value)
        if kind is int or kind is bool or value is None or kind is bytes:
            return value
        if isinstance(value, dict):
            fields = tuple(value)
            if normalize is not None and not all(type(k) is str for k in fields):
                # StateLog historically stringifies keys, including collisions.
                value = {str(k): v for k, v in value.items()}
                fields = tuple(value)
            index = self.structures.get(fields)
            if index is None:
                index = len(self.structures)+1
                self.db.execute("INSERT INTO record_structures VALUES(?,?)", (index, msgpack.packb(fields, use_bin_type=True)))
                self.structures[fields] = index
            return msgpack.ExtType(10, msgpack.packb([index, *[self.encode(v, normalize) for v in value.values()]], use_bin_type=True))
        if isinstance(value, str) and len(value) <= 160:
            cached = self._symbol_payloads.get(value)
            if cached is not None:
                return cached
            index = self.symbols.get(value)
            if index is None and len(self.symbols) < 16384:
                index = len(self.symbols)+1
                self.db.execute("INSERT INTO record_symbols VALUES(?,?)", (index, value))
                self.symbols[value] = index
            if index is not None:
                payload = msgpack.ExtType(11, msgpack.packb(index))
                self._symbol_payloads[value] = payload
                return payload
        if isinstance(value, (list, tuple)):
            # Numeric vectors require no symbol or structure lookup. Preserve
            # nonfinite normalization and the original treatment of subclasses.
            if len(value) >= 3 and all(type(v) is float and (normalize is None or isfinite(v)) for v in value):
                return list(value)
            return [self.encode(v, normalize) for v in value]
        if normalize is not None:
            converted = normalize(value)
            if type(converted) is PlainNumeric:
                return converted.value
            if converted is not value:
                return self.encode(converted, normalize)
        return value

    def pack(self, value, normalize=None):
        return msgpack.packb(self.encode(value, normalize), use_bin_type=True)

    def extension(self, code, data):
        if code == 10:
            index, *values = msgpack.unpackb(data, raw=False, ext_hook=self.extension)
            fields = self.read_structures.get(index)
            if fields is None:
                row = self.db.execute("SELECT fields FROM record_structures WHERE id=?", (index,)).fetchone()
                if row is None: raise ValueError("Missing log record structure")
                fields = msgpack.unpackb(row[0], raw=False); self.read_structures[index] = fields
            if len(fields) != len(values): raise ValueError("Malformed log record")
            return dict(zip(fields, values))
        if code == 11:
            index = msgpack.unpackb(data)
            if index not in self.read_symbols:
                row = self.db.execute("SELECT value FROM record_symbols WHERE id=?", (index,)).fetchone()
                if row is None: raise ValueError("Missing log symbol")
                self.read_symbols[index] = row[0]
                if len(self.read_symbols) > 2048: self.read_symbols.popitem(last=False)
            return self.read_symbols[index]
        raise ValueError(f"Unknown log-language extension {code}")

    def unpack(self, payload):
        return msgpack.unpackb(payload, raw=False, ext_hook=self.extension)
