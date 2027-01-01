"""Reuse only complete, byte-verified immutable geometry preparations on recovery."""
import hashlib
import ast
import importlib.metadata
import json
import re
import shutil
import sqlite3
import tempfile
import sys
from pathlib import Path

import numpy as np


def geometry_modules():
    """Transitive local computation dependencies, excluding journal plumbing."""
    root=Path(__file__).parent
    pending=['preparation','prepared_cache','config','meshing_worker']
    # Isolated machine motion starts only after the geometry archive closes.
    excluded={'audit','algorithm','snapshot','log_codec','native_formats','instruction_blocks','isolated_motion'}
    found=set()
    while pending:
        name=pending.pop()
        if name in found or name in excluded:continue
        path=root/(name+'.py')
        if not path.is_file():continue
        found.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node,ast.ImportFrom) and node.level:
                pending.extend([node.module.split('.')[0]] if node.module else [a.name.split('.')[0] for a in node.names])
            elif isinstance(node,ast.Import):
                pending.extend(a.name.split('.')[1] for a in node.names if a.name.startswith('sn_slicer.'))
    return [root/(name+'.py') for name in sorted(found)]


def _read_index(run, name):
    try:
        p = run / name
        if p.is_symlink(): return {}
        data = json.loads(p.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _copy_verified(entry, key, run, target, cache, *, check_index=True):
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
        # Explicit resume copies a payload recorded by the same writer.
        # Historical discovery additionally checks the archive directory.
        if check_index:
            # Completed archives have a positive count, unlike the 22-byte empty
            # zip left by a failed worker. The trusted index already certifies
            # the file contents; this also guards empty/corrupt legacy outputs.
            from zipfile import ZipFile, BadZipFile
            try:
                with ZipFile(temporary) as archive:
                    count = json.loads(archive.read('count.json'))
                    if type(count) is not int or count <= 0: return False
                    # read_paths consumes exactly 0..count-1. Bound the range
                    # by actual directory entries before checking each index.
                    names = set(archive.namelist())
                    if len(names) != len(archive.infolist()): return False
                    if sum(name.endswith('/meta.json') for name in names) != count:
                        return False
                    if any(f'{i}/meta.json' not in names for i in range(count)):
                        return False
            except (BadZipFile, KeyError, ValueError, OSError):
                return False
        temporary.replace(target)
        return True
    except OSError:
        return False
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


def resume_lineage_indexes(source, *, max_depth=16):
    """Yield prepared-chunk indexes recorded by a resumed session's ancestors.

    A resumed run may itself die before publishing its own index, or may
    have recovered recorded source-run archives without republishing them.
    Follow the saved ``resumed_from`` chain and read both ordinary and
    parallel prepared-cache indexes, newest ancestor first. Callers still
    verify every copied archive against the recorded SHA-256 before use.
    """
    from .snapshot import StateReader
    path=Path(source)
    seen_runs=set()
    seen_files=set()
    for _ in range(max_depth):
        try:
            run=path.parent.resolve()
            if run in seen_runs or path in seen_files or not path.is_file():
                break
            seen_runs.add(run);seen_files.add(path)
            reader=StateReader(path,recover=False)
            try:
                resumed=reader.state('resumed_from')
            finally:
                reader.close()
            if not isinstance(resumed,dict) or not isinstance(resumed.get('file'),str):
                break
            next_path=Path(resumed['file'])
            next_run=next_path.parent
            entries={}
            for name in ('prepared-cache.json','prepared-parallel-cache.json'):
                for key,entry in _read_index(next_run,name).items():
                    if key not in entries and isinstance(entry,dict):
                        entries[key]=entry
            if entries:
                yield next_run, entries
            path=next_path
        except (OSError,ValueError,RuntimeError,sqlite3.DatabaseError):
            break


class PreparedCache:
    def __init__(self,settings,directory,source=None,*,index_name='prepared-cache.json'):
        self.directory=Path(directory)
        self.source=Path(source).parent if source else None
        self.index_name=index_name
        self.records = _read_index(self.directory, index_name)
        self.previous = _read_index(self.source, index_name) if self.source else {}
        digest=hashlib.sha256()
        for module in geometry_modules():
            digest.update(module.name.encode());digest.update(module.read_bytes())
        for library in ('numpy','scipy','trimesh','shapely','tetgen','manifold3d','pyvista','vtk','networkx','rtree'):
            try:version=importlib.metadata.version(library)
            except importlib.metadata.PackageNotFoundError:version='missing'
            digest.update(f'{library}:{version}'.encode())
        digest.update(sys.version.encode())
        digest.update(settings.model_dump_json(exclude={'run_directory','output_directory','performance_profiling'}).encode())
        self.base=digest.digest()

    def key(self,chunk):
        digest=hashlib.sha256(self.base)
        # The same coordinates can describe a substrate or a skin boundary.
        # They control different paths. Rejoining also depends on the
        # predecessor list and remaining chunk depth.
        digest.update(repr((chunk.substrate is not None, chunk.skin_context is not None,
                            getattr(chunk, 'depth', 0), tuple(getattr(chunk, 'after', ())))).encode())
        for array in (chunk.mesh.vertices,chunk.mesh.faces,chunk.support_points,chunk.to_part,
                      *(() if chunk.substrate is None else (chunk.substrate.vertices,chunk.substrate.faces)),
                      *(() if chunk.skin_context is None else (chunk.skin_context.vertices,chunk.skin_context.faces))):
            value=np.ascontiguousarray(array)
            digest.update(value.dtype.str.encode());digest.update(str(value.shape).encode());digest.update(value.tobytes())
        digest.update(str(chunk.parent).encode())
        digest.update(repr((chunk.internal_bottom,chunk.internal_top,chunk.layer_offset)).encode())
        digest.update(repr((chunk.classification or {}).get('field')).encode())
        for region in chunk.homogeneity:
            # The full representative polygon, including its vertex order,
            # participates in actual generated paths.
            digest.update(json.dumps(region.record(), sort_keys=True).encode())
            digest.update(region.section.wkb)
        return digest.hexdigest()

    @staticmethod
    def file_hash(path):
        with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

    def reuse(self,chunk,target):
        if self.source is None:
            return False
        entry = self.previous.get(chunk.id)
        if not entry or not _copy_verified(entry, self.key(chunk), self.source, Path(target), self, check_index=False):
            return False
        self.record(chunk,target)
        return True

    def record(self,chunk,path,*,key=None):
        self.records[chunk.id]={'key':self.key(chunk) if key is None else key,
                                'file':Path(path).name,'sha256':self.file_hash(path)}
        target=self.directory/self.index_name;temporary=target.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.records),encoding='utf-8');temporary.replace(target)
