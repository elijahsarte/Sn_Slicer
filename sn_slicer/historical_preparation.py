"""Fresh-run reuse of certified geometry only, never prior machine motion.

Keep this selection outside the geometry dependency graph so a routing/cache
policy revision does not invalidate existing geometry fingerprints.
"""
from pathlib import Path
import json
import re
import shutil
import tempfile

from .prepared_cache import PreparedCache

_RUN_NAME = re.compile(r'\d{8}T\d{6}-[0-9a-f]{8}\Z')
_INDEXES = ('prepared-parallel-cache.json', 'prepared-cache.json')


def _previous_runs(directory):
    directory = Path(directory)
    try:
        return sorted((p for p in directory.parent.iterdir()
                       if p != directory and _RUN_NAME.fullmatch(p.name)
                       and not p.is_symlink() and p.is_dir()), reverse=True)
    except OSError:
        return []


def _read_index(run, name):
    try:
        p = run / name
        if p.is_symlink(): return {}
        data = json.loads(p.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _copy_verified(entry, key, run, target, cache):
    if not isinstance(entry, dict) or entry.get('key') != key:
        return False
    name = entry.get('file')
    if not isinstance(name, str) or Path(name).name != name or not name.endswith('.snpaths'):
        return False
    source = run / 'prepared' / name
    if source.is_symlink() or source.parent.is_symlink(): return False
    digest = entry.get('sha256')
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest): return False
    temporary = None
    try:
        # Validate the exact copied bytes, not a source that might change
        # between hashing and copying. Never publish a partial archive.
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.pending', delete=False) as stream:
            temporary = Path(stream.name)
        shutil.copyfile(source, temporary)
        if cache.file_hash(temporary) != digest: return False
        # Completed archives have a positive count, unlike the 22-byte empty
        # zip left by a failed worker. The trusted index already certifies
        # the file contents; this also guards empty/corrupt legacy outputs.
        from zipfile import ZipFile, BadZipFile
        try:
            with ZipFile(temporary) as archive:
                count = json.loads(archive.read('count.json'))
                if type(count) is not int or count <= 0: return False
                if '0/meta.json' not in archive.namelist(): return False
        except (BadZipFile, KeyError, ValueError, OSError):
            return False
        temporary.replace(target)
        return True
    except OSError:
        return False
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


def recover_historical_geometry(chunks, settings, audit):
    """Return complete matched chunk archives and a partial-chart cache source.

    An incomplete or incompatible historical run is not an error. Existing
    geometry search and all live motion/material checks remain the fallback.
    """
    # Native CAD sections can depend on external provenance not represented
    # by the legacy mesh fingerprint. Do not widen reuse to that case.
    if any(getattr(getattr(c, field, None), "metadata", {}).get("native_section")
           for c in chunks for field in ("mesh", "substrate", "skin_context", "part_mesh")):
        return {}, None
    runs = _previous_runs(audit.directory)
    if not runs: return {}, None
    # Existing chart cache checks every piece's complete fingerprint and hash.
    # Choose the newest run containing a chart index; even failed runs can
    # contain completed independent pieces. This is not an instruction resume.
    anchor = None
    for run in runs:
        if any(p.is_file() and not p.is_symlink() for p in run.glob('attachment-*.json')):
            for name in ('partial.snreplay', 'events.jsonl'):
                candidate = run / name
                if candidate.is_file() and not candidate.is_symlink():
                    anchor = candidate; break
        if anchor is not None: break
    directory = Path(audit.directory) / 'prepared'
    directory.mkdir(exist_ok=True)
    cache = PreparedCache(settings, audit.directory, index_name=_INDEXES[0])
    # The presentation switch does not participate in geometry or material
    # acceptance. Legacy PreparedCache keys nevertheless include it. Compute
    # BOTH exact legacy keys with the same geometry, code, dependencies and
    # every other setting. Keep the fingerprint implementation byte-stable:
    # changing prepared_cache.py would itself invalidate all existing keys.
    alternate_cache = PreparedCache(
        settings.model_copy(update={'visual_enabled': not settings.visual_enabled}),
        audit.directory, index_name=_INDEXES[0])
    indexes = [(run, _read_index(run, name)) for run in runs for name in _INDEXES]
    results = {}
    for chunk in chunks:
        audit.checkpoint()
        # Preserve live homogeneous/shortcut cursors, as in prepare_parallel.
        if chunk.parent is None or chunk.substrate is None or (settings.fast_slicing and chunk.homogeneity):
            continue
        key = cache.key(chunk)
        alternate_key = alternate_cache.key(chunk)
        target = directory / (chunk.id + '.snpaths')
        for run, entries in indexes:
            entry = entries.get(chunk.id)
            if not isinstance(entry, dict):
                continue
            source_key = entry.get('key')
            if source_key not in (key, alternate_key):
                continue
            if _copy_verified(entry, source_key, run, target, cache):
                # Publish under the current exact key, not the prior display
                # mode's key. All future consumers see a normal cache hit.
                cache.record(chunk, target, key=key)
                results[chunk.id] = target
                audit.emit('prepared_historical_recovery', 'Recovered exactly matching certified geometry from a previous run; machine motion will be checked anew',
                           data={'chunk':chunk.id,'source_run':run.name,'geometry_only':True,
                                 'visualization_only_key_match':source_key != key})
                break
    if anchor is not None:
        audit.emit('prepared_historical_piece_source', 'Enabled exact-key reuse of completed attachment charts from the previous run',
                   data={'source_run':anchor.parent.name,'geometry_only':True})
    return results, anchor
