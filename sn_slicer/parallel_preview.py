"""Concurrent geometry *preparation* previews, not virtual printheads.

A worker has no joint pose or permission to commit material.  Source-model
vertices and short sampled, completed candidate paths can nonetheless be
shown together for every worker.  They are shown in distinct colours and are
not added to the accepted deposition/path batches.
"""
from collections import deque

import numpy as np

# Slot identity, not chunk identity, determines the colour in the overlay.
WORKER_COLORS = ('#1976c9', '#a247be', '#008d83', '#c67b0d', '#9b5076', '#517b27')
WORKER_COLOR_NAMES = ('blue', 'purple', 'teal', 'amber', 'rose', 'olive')


def _points(value, limit):
    """Validate untrusted serialized geometry and cap GPU/host memory."""
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return np.empty((0, 3), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        return np.empty((0, 3), dtype=np.float64)
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    return points.copy()


def preview_polylines(paths):
    """Build disconnected VTK line cells; no false links between paths."""
    valid = [_points(p, 96) for p in paths]
    valid = [p for p in valid if len(p) > 1]
    if not valid:
        return np.empty((0, 3)), np.empty(0, dtype=np.int64)
    coordinates = np.concatenate(valid)
    cells = []
    offset = 0
    for vertices in valid:
        cells.extend([len(vertices), *range(offset, offset + len(vertices))])
        offset += len(vertices)
    return coordinates, np.asarray(cells, dtype=np.int64)


class ParallelPreview:
    def __init__(self, plotter):
        self.plotter = plotter
        self.tracks = {}
        self.actors = {}
        self.completed = {}
        self.completed_actors = {}
        self.frozen_at = None
        self._last_text = None

    def _remove_actors(self, slot):
        for actor in self.actors.pop(slot, ()):
            try:
                self.plotter.remove_actor(actor, render=False)
            except (AttributeError, RuntimeError, ValueError):
                pass

    def remove(self, slot):
        self.tracks.pop(slot, None)
        self._remove_actors(slot)
        if not self.tracks:
            self.plotter.remove_actor('parallel-preview-label', render=False)
            self._last_text = None

    def clear(self):
        for slot in tuple(self.actors):
            self._remove_actors(slot)
        for chunk,actors in tuple(self.completed_actors.items()):
            for actor in actors:
                try:self.plotter.remove_actor(actor,render=False)
                except (AttributeError,RuntimeError,ValueError):pass
        self.completed_actors.clear()
        self.completed.clear()
        self.tracks.clear()
        self.frozen_at = None
        self._last_text = None
        self.plotter.remove_actor('parallel-preview-label', render=False)

    @staticmethod
    def _new_track(chunk):
        return {'chunk': chunk, 'state': 'preparing', 'paths': 0,
                'outline': np.empty((0, 3)), 'preview_paths': deque(maxlen=32),
                'revision': 1, 'drawn_revision': 0}

    def ingest(self, update):
        slot, chunk, action = update.get('slot'), update.get('chunk'), update.get('action')
        if not isinstance(slot, int) or slot < 0 or slot >= 128 or not isinstance(chunk, str):
            return
        if action == 'committed':
            # The ordinary accepted-orange toolpath now exists in the replay.
            # Do not leave the old blue/purple geometry-only workers drawn on
            # top of a fully committed deposition chunk.
            self.completed.pop(chunk, None)
            for actor in self.completed_actors.pop(chunk, ()):
                try:
                    self.plotter.remove_actor(actor, render=False)
                except (AttributeError, RuntimeError, ValueError):
                    pass
            if slot in self.tracks and self.tracks[slot]['chunk'] == chunk:
                self._remove_actors(slot)
                self.tracks.pop(slot, None)
            self._last_text = None
            return
        if action == 'start':
            self._remove_actors(slot)
            self.tracks[slot] = self._new_track(chunk)
            self.tracks[slot]['outline'] = _points(update.get('outline_points', []), 1400)
        elif action in ('progress', 'stage', 'done'):
            track = self.tracks.setdefault(slot, self._new_track(chunk))
            if track['chunk'] != chunk:
                self._remove_actors(slot)
                self.tracks[slot] = track = self._new_track(chunk)
            if action == 'progress':
                track['paths'] = max(track['paths'], int(update.get('paths', 0)))
                if update.get('layer') is not None:
                    track['layer'] = int(update['layer'])
                path = _points(update.get('preview_path', []), 96)
                if len(path) > 1:
                    track['preview_paths'].append(path)
                    track['revision'] += 1
            elif action == 'stage':
                track['status'] = str(update.get('stage', 'working')).replace('_', ' ')
            else:
                track['state'] = 'ready'
                # Preserve the last recorded geometry after the worker starts
                # another chunk. It remains a *prepared* preview, not falsely
                # displayed as already extruded machine material.
                self.completed[chunk]={'slot':slot,'outline':track['outline'].copy(),
                                       'paths':tuple(p.copy() for p in track['preview_paths'])}
        else:
            return
        self._last_text = None

    def _draw_slot(self, slot, track, bed):
        if track['revision'] != track['drawn_revision']:
            self._remove_actors(slot)
            import pyvista as pv
            actors = []
            color = WORKER_COLORS[slot % len(WORKER_COLORS)]
            outline = track['outline']
            if len(outline):
                actor = self.plotter.add_mesh(pv.PolyData(outline), color=color,
                                              point_size=4, render_points_as_spheres=True,
                                              opacity=.30, lighting=False, pickable=False,
                                              name=f'geometry-worker-{slot}-source',
                                              reset_camera=False, render=False)
                actors.append(actor)
            points, lines = preview_polylines(track['preview_paths'])
            if len(lines):
                mesh = pv.PolyData(points)
                mesh.lines = lines
                actor = self.plotter.add_mesh(mesh, color=color, line_width=3,
                                              opacity=.88, lighting=False, pickable=False,
                                              name=f'geometry-worker-{slot}-paths',
                                              reset_camera=False, render=False)
                actors.append(actor)
            self.actors[slot] = actors
            track['drawn_revision'] = track['revision']
        for actor in self.actors.get(slot, ()):
            if bed is not None:
                actor.user_matrix = bed
            actor.visibility = True

    def redraw(self, bed, now, visible=True):
        if visible:
            for chunk,record in self.completed.items():
                if chunk not in self.completed_actors:
                    import pyvista as pv
                    color=WORKER_COLORS[record['slot']%len(WORKER_COLORS)]
                    actors=[]
                    points,lines=preview_polylines(record['paths'])
                    if len(lines):
                        poly=pv.PolyData(points);poly.lines=lines
                        actors.append(self.plotter.add_mesh(poly,color=color,line_width=2,
                                      opacity=.50,lighting=False,pickable=False,
                                      name=f'prepared-chunk-{chunk}-paths',reset_camera=False,render=False))
                    if len(record['outline']):
                        actors.append(self.plotter.add_mesh(pv.PolyData(record['outline']),
                                      color=color,point_size=3,opacity=.20,
                                      render_points_as_spheres=True,lighting=False,pickable=False,
                                      name=f'prepared-chunk-{chunk}-source',reset_camera=False,render=False))
                    self.completed_actors[chunk]=actors
                for actor in self.completed_actors[chunk]:
                    if bed is not None:actor.user_matrix=bed
                    actor.visibility=True
        else:
            for actors in self.completed_actors.values():
                for actor in actors:actor.visibility=False
        if not self.tracks or not visible:
            for actors in self.actors.values():
                for actor in actors:
                    actor.visibility = False
            if self._last_text is not None:
                self.plotter.remove_actor('parallel-preview-label', render=False)
                self._last_text = None
            return
        lines = ['GEOMETRY PREPARATION  (NOT PRINTING)']
        for slot, track in sorted(self.tracks.items()):
            self._draw_slot(slot, track, bed)
            detail = f"{track['paths']} paths" if track['state'] == 'preparing' else 'paths ready'
            if track['state'] == 'preparing' and track.get('paths') == 0 and track.get('status'):
                detail = track['status']
            elif track['state'] == 'preparing' and 'layer' in track:
                detail += f" / layer {track['layer'] + 1}"
            lines.append(f"Worker {slot+1} ({WORKER_COLOR_NAMES[slot % len(WORKER_COLOR_NAMES)]}): "
                         f"{track['chunk']} / {detail}")
        text = '\n'.join(lines)
        if text != self._last_text:
            self._last_text = text
            # View cube occupies the upper-right; place the readable ordinary
            # sans-serif overlay away from that independent Qt widget.
            self.plotter.add_text(text, position='upper_left', font='arial',
                                  font_size=10, color='#263b52',
                                  name='parallel-preview-label', render=False)
