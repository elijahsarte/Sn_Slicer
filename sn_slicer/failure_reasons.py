"""Deterministic per-search diagnostics with one witness per rejection code."""
from copy import deepcopy


class ReasonCounts:
    def __init__(self):
        self._records = {}

    def add(self, code, **details):
        if code not in self._records:
            self._records[code] = dict(code=code, count=0, details=deepcopy(details))
        self._records[code]['count'] += 1

    def records(self):
        return deepcopy(list(self._records.values()))
