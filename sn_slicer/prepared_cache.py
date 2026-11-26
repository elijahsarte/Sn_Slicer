"""Reuse only complete, byte-verified immutable geometry preparations on recovery."""
import hashlib
import ast
import importlib.metadata
import json
import shutil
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


class PreparedCache:
    def __init__(self,settings,directory,source=None,*,index_name='prepared-cache.json'):
        self.directory=Path(directory)
        self.source=Path(source).parent if source else None
        self.index_name=index_name
        self.records={}
        try:self.records=json.loads((self.directory/index_name).read_text(encoding='utf-8'))
        except (OSError,ValueError):pass
        self.previous={}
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
        if self.source:
            try:self.previous=json.loads((self.source/index_name).read_text(encoding='utf-8'))
            except (OSError,ValueError):pass

    def key(self,chunk):
        digest=hashlib.sha256(self.base)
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
        entry=self.previous.get(chunk.id)
        if not entry or entry.get('key')!=self.key(chunk):return False
        name=entry.get('file','')
        if Path(name).name!=name or not name.endswith('.snpaths'):return False
        source=self.source/'prepared'/name
        try:
            if self.file_hash(source)!=entry.get('sha256'):return False
            shutil.copyfile(source,target)
        except OSError:return False
        self.record(chunk,target)
        return True

    def record(self,chunk,path,*,key=None):
        self.records[chunk.id]={'key':self.key(chunk) if key is None else key,
                                'file':Path(path).name,'sha256':self.file_hash(path)}
        target=self.directory/self.index_name;temporary=target.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.records),encoding='utf-8');temporary.replace(target)
