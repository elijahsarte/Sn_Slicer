"""Independent, non-blocking homogeneous *virtual subchunk* discovery.

This is not the parallel machine-instruction planner.  A separate spawned
process examines a chunk's immutable triangular surface and partitions the
local build-Z interval into constant-section and variable-section slabs.
The owner may install a complete-section certificate at a future layer
boundary, but never treats one constant island as proof about the whole layer.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np


class _SilentAudit:
    def checkpoint(self):
        pass

    def emit(self, *args, **kwargs):
        pass


def _partition(bounds, regions, height):
    """Cover every part of the chunk by disjoint homogeneous/variable slabs."""
    bottom, top = map(float, bounds)
    cursor = bottom
    output = []
    for region in sorted(regions, key=lambda r: (r.bottom, r.top)):
        a, b = max(bottom, region.bottom), min(top, region.top)
        if b <= a or a < cursor-1e-8:
            continue
        if a > cursor+1e-8:
            output.append({'type': 'variable', 'bottom_mm': cursor, 'top_mm': a})
        output.append({'type': 'homogeneous', 'bottom_mm': a, 'top_mm': b,
                       'first_layer': region.first_layer, 'last_layer': region.last_layer,
                       'islands': int(len(getattr(region.section, 'geoms', ())) or 1)})
        cursor = b
    if cursor < top-1e-8:
        output.append({'type': 'variable', 'bottom_mm': cursor, 'top_mm': top})
    return output


def _analyze(vertices, faces, settings_data):
    import trimesh
    from .config import Settings
    from .homogeneity import homogeneous_regions
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=False)
    settings = Settings.model_validate(settings_data)
    regions = homogeneous_regions(mesh, settings, _SilentAudit())
    return {'regions': regions,
            'virtual_subchunks': _partition(mesh.bounds[:, 2], regions, settings.layer_height),
            'vertex_planes': int(len(np.unique(mesh.vertices[:, 2])))}


class ShortcutDiscovery:
    """One low-priority worker, distinct from parallel geometry/motion workers.

    Polling is constant-time when no result has arrived.  The worker process
    never references the main planner, Qt, the audit journal or live material.
    """
    def __init__(self, chunks, settings, audit):
        self.audit = audit
        self.chunks = list(chunks)
        self.executor = None
        self.futures = {}
        self.enabled = False
        self.closed = False
        self.start(settings)

    def start(self, settings):
        if self.closed or self.enabled or not settings.fast_slicing or settings.backend != 'builtin':
            return
        candidates = self.chunks
        if settings.instruction_shortcut_version >= 7:
            from .homogeneity import covers_whole_chunk
            candidates = [c for c in candidates if not covers_whole_chunk(c, settings)]
        if not candidates:
            self.enabled = True
            return
        if self.executor is None:
            self.executor = ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'))
        data = settings.model_dump()
        # Submission is cheap; processing is asynchronous.  The root chunk is
        # first because it normally starts deposition before its dependents.
        for chunk in candidates:
            self.futures[chunk.id] = self.executor.submit(
                _analyze, np.asarray(chunk.mesh.vertices), np.asarray(chunk.mesh.faces), data)
        self.enabled = True
        self.audit.emit('shortcut_discovery', 'Started independent homogeneous/variable subchunk discovery',
                        data={'chunks': len(self.futures), 'worker_processes': 1})

    def take(self, chunk_id):
        future = self.futures.get(chunk_id)
        if future is None or not future.done():
            return None
        del self.futures[chunk_id]
        try:
            result = future.result()
        except Exception as exc:
            self.audit.emit('shortcut_discovery_error', 'Independent shortcut analysis failed',
                            level='WARNING', data={'chunk': chunk_id, 'reason': str(exc)})
            return {}
        self.audit.emit('shortcut_discovery_ready', 'Independent homogeneous/variable subchunks identified',
                        data={'chunk': chunk_id, 'virtual_subchunks': result['virtual_subchunks'],
                              'certified_intervals': len(result['regions']),
                              'vertex_planes': result['vertex_planes']})
        return result

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None
