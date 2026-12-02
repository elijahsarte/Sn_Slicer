"""Incremental toolpath geometry with a bounded solid-detail window."""
from collections import deque
from itertools import chain

import numpy as np


def bead_mesh(points, normals, width, height):
    """Nominal bead boxes, with the commanded path on their upper surface."""
    import pyvista as pv

    edges = np.asarray(points).reshape(-1, 2, 3)
    direction = edges[:, 1]-edges[:, 0]
    length = np.linalg.norm(direction, axis=1)
    tangent = direction/length[:, None]
    up = np.asarray(normals)-tangent*np.sum(normals*tangent, axis=1)[:, None]
    magnitude = np.linalg.norm(up, axis=1)
    invalid = magnitude < 1e-10
    if invalid.any():
        helper = np.tile([0., 0., 1.], (invalid.sum(), 1))
        helper[np.abs(tangent[invalid, 2]) > .9] = [0., 1., 0.]
        up[invalid] = helper-tangent[invalid]*np.sum(helper*tangent[invalid], axis=1)[:, None]
        magnitude = np.linalg.norm(up, axis=1)
    up /= magnitude[:, None]
    widths = np.broadcast_to(width, (len(edges),))
    heights = np.broadcast_to(height, (len(edges),))
    side = np.cross(up, tangent)*widths[:, None]/2
    top = np.stack((edges[:, 0]-side, edges[:, 1]-side,
                    edges[:, 1]+side, edges[:, 0]+side), axis=1)
    vertices = np.concatenate((top, top-up[:, None, :]*heights[:, None, None]), axis=1)
    faces = np.array([[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1],
                      [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]])
    ids = faces[None, :, :]+8*np.arange(len(edges))[:, None, None]
    cells = np.concatenate((np.full((*ids.shape[:2], 1), 4), ids), axis=2).ravel()
    return pv.PolyData(vertices.reshape(-1, 3), faces=cells)


def line_mesh(points):
    """Exact disconnected commanded segments, without volumetric bead faces."""
    import pyvista as pv

    count = len(points)//2
    cells = np.column_stack((np.full(count, 2), np.arange(0, count*2, 2),
                             np.arange(1, count*2, 2))).ravel()
    return pv.PolyData(points, lines=cells, deep=False)


class PathBatches:
    def __init__(self, plotter, colors, limit=50000, batch_size=1024, *, preserve_history=False, solid_wall_history=False):
        self.plotter, self.colors = plotter, colors
        self.limit, self.batch_size = limit, batch_size
        self.batches = deque()
        self.history = deque()
        self.preserve_history = preserve_history
        self.solid_wall_history = solid_wall_history
        self._replay_index = None
        self.active = {}
        self.retained = 0
        self.serial = 0
        self.line_width = .45
        self.layer_height = .4
        self.visibility = {"wall": True, "solid": True, "infill": True, "transition": False}

    def visible(self, mode, group):
        return self.visibility.get(mode, True) and self.visibility.get(group, True)

    def _all_batches(self):
        return chain(self.history, self.batches)

    def _solid_history(self, mode, group):
        return self.solid_wall_history and mode != "transition" and group == "wall"

    @staticmethod
    def _depth_priority(actor, mode, group):
        # Keep coplanar deposited shell faces in front of interior fill.
        # This is a render-only depth bias, never a change to motion labels.
        mapper = actor.mapper
        if hasattr(mapper, "SetRelativeCoincidentTopologyPolygonOffsetParameters"):
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            units = -4. if group == "wall" and mode != "transition" else 4.
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0., units)
            mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0., units)

    def seek(self, index, start, end):
        # Only rebuild changed ranges; older full blocks keep their actors.
        existing = {}
        if self._replay_index is index:
            for batch in self._all_batches():
                key = batch.get("replay_key")
                if key is not None:
                    existing.setdefault((key[0], key[1], batch.get("historical", False)), []).append(batch)
        block_size = max(self.batch_size, min(8192, self.limit//8))
        def collect(first, last, historical):
            result = deque()
            for lo in range(first//block_size*block_size, last, block_size):
                a, b = max(first, lo), min(last, lo+block_size)
                if a >= b:
                    continue
                cached = existing.pop((a, b, historical), None)
                if cached is not None:
                    result.extend(cached)
                    continue
                for key, (mode, group), points, ids, normals in index.batches(a, b, block_size):
                    edges = points[np.column_stack((ids-1, ids))].reshape(-1, 3)
                    batch = {"mode": mode, "group": group, "points": edges, "count": len(ids),
                             "normals": None if historical and not self._solid_history(mode, group) else normals[ids], "actor": None,
                             "dirty": True, "id": self.serial, "replay_key": key,
                             "historical": historical}
                    self.serial += 1
                    result.append(batch)
            return result
        history = collect(0, start, True) if self.preserve_history and start else deque()
        batches = collect(start, end, False)
        retained_ids = {batch["id"] for batch in chain(history, batches)}
        for batch in self._all_batches():
            if batch["id"] not in retained_ids and batch["actor"] is not None:
                self.plotter.remove_actor(batch["actor"], render=False)
        self.history, self.batches = history, batches
        self.active.clear()
        self.retained = end-start
        self._replay_index = index

    def append(self, mode, start, end, role="", kind="", normal=(0., 0., 1.)):
        group = self.path_group(mode, role, kind)
        key = (mode, group)
        batch = self.active.get(key)
        if batch is None or batch["count"] >= self.batch_size:
            batch = {"mode": mode, "group": group, "key": key, "points": np.empty((self.batch_size*2, 3)), "normals": np.empty((self.batch_size, 3)), "count": 0, "actor": None, "dirty": True, "id": self.serial}
            self.serial += 1; self.active[key] = batch; self.batches.append(batch)
        index = batch["count"]*2
        batch["points"][index:index+2] = (start, end)
        batch["normals"][batch["count"]] = normal
        batch["count"] += 1; batch["dirty"] = True; self.retained += 1
        while self.retained > self.limit and len(self.batches) > 1:
            old = self.batches.popleft(); self.retained -= old["count"]
            if self.active.get(old.get("key")) is old:
                del self.active[old["key"]]
            if self.preserve_history:
                # Retain every accepted segment (including transitions, which
                # remain hidden by default). Discard only costly bead detail.
                old["historical"] = True
                old["points"] = old["points"][:old["count"]*2].copy()
                old["normals"] = (old["normals"][:old["count"]].copy()
                                  if self._solid_history(old["mode"],old["group"]) else None)
                old["dirty"] = True
                self.history.append(old)
            elif old["actor"] is not None:
                self.plotter.remove_actor(old["actor"], render=False)

    def set_dimensions(self, width, height):
        if (width, height) != (self.line_width, self.layer_height):
            self.line_width, self.layer_height = width, height
            for batch in self._all_batches():
                if batch["normals"] is not None:
                    batch["dirty"] = True

    def set_visible(self, group, visible):
        self.visibility[group] = visible
        for batch in self._all_batches():
            if batch["actor"] is not None:
                batch["actor"].visibility = self.visible(batch["mode"], batch["group"])

    def flush(self, matrix=None):
        for batch in self._all_batches():
            if batch["dirty"]:
                count = batch["count"]
                points = batch["points"][:count*2]
                historical = batch.get("historical", False)
                line_only = batch["mode"] == "transition" or (historical and not self._solid_history(batch["mode"], batch["group"]))
                data = (line_mesh(points) if line_only
                        else bead_mesh(points, batch["normals"][:count], self.line_width, self.layer_height))
                actor = batch["actor"]
                if actor is None:
                    mode = batch["mode"]
                    group = batch["group"]
                    # Saved/new planner modes must remain drawable even when
                    # an older caller supplies a smaller palette.
                    color = self.colors.get(mode, "#c13d57") if group in ("wall", "transition") or mode != "conventional" else "#649ea6" if group == "infill" else "#72bda8"
                    actor = self.plotter.add_mesh(data, color=color, line_width=2 if historical and line_only else 1, opacity=.2 if mode == "transition" else 1, name=f"path-batch-{batch['id']}", reset_camera=False, render=False)
                    batch["actor"] = actor
                    if self.solid_wall_history:
                        self._depth_priority(actor, mode, group)
                    actor.visibility = self.visible(mode, group)
                else:
                    actor.mapper.SetInputData(data)
                    if historical and line_only and hasattr(actor, "prop"):
                        actor.prop.line_width = 2
                batch["dirty"] = False
            if matrix is not None and batch["actor"] is not None:
                batch["actor"].user_matrix = matrix

    def clear(self):
        for batch in self._all_batches():
            if batch["actor"] is not None:
                self.plotter.remove_actor(batch["actor"], render=False)
        self.batches.clear(); self.history.clear(); self.active.clear(); self.retained = 0
        self._replay_index = None

    def counts(self):
        return {mode: sum(b["count"] for b in self._all_batches() if b["mode"] == mode) for mode in self.colors}

    @staticmethod
    def motion_mode(command, interpolated=False):
        if command['kind'] != 'extrude':
            return 'transition'
        return 'interpolated' if interpolated else command['mode']

    @staticmethod
    def path_group(mode, role, kind):
        if mode == "transition":
            return kind if kind in ("travel", "transform") else "transition"
        return role if role in ("solid", "infill") else "wall"
