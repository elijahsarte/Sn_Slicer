"""Compact random-access index for the viewport, independent of printer recovery."""
from array import array
from bisect import bisect_right
from collections import defaultdict
from math import dist
import threading

import numpy as np
from .rendering import PathBatches


OVERLAY_STAGES = ("machine", "chunk", "attachment", "rotation_field", "deformation",
                  "classify", "support_proposal", "deposition_support", "assumed_substrate",
                  "parallel_worker", "prepared_path", "failure", "collision")


class ReplayView:
    def __init__(self):
        self.positions = array("Q")
        self.points = array("d")
        self.normals = array("d")
        self.segments = array("Q")
        self.styles = array("B")
        self.keys = []
        self.overlays = defaultdict(lambda: array("Q"))
        self.previous = None
        self._lock=threading.RLock()

    def motion(self, position, command):
        with self._lock:self._motion(position,command)

    def _motion(self, position, command):
        point = command["point"]
        if self.previous is not None and dist(self.previous, point) > 1e-7:
            mode = command["mode"] if command["kind"] == "extrude" else "transition"
            group = PathBatches.path_group(mode, command.get("role"), command["kind"])
            key = mode, group
            if key not in self.keys:
                self.keys.append(key)
            self.styles.append(self.keys.index(key))
            self.segments.append(len(self.positions))
        self.positions.append(position)
        self.points.extend(point)
        self.normals.extend(command.get("normal", (0., 0., 1.)))
        self.previous = point

    def event(self, position, event):
        with self._lock:self._event(position,event)

    def _event(self, position, event):
        from .instruction_blocks import deferred, records
        if deferred(event):
            return
        visual = event.get("visual", {})
        if 'instruction_blocks' in visual:
            for block in visual['instruction_blocks']:
                for command in records(block):
                    self.motion(position, command)
            return
        command = visual.get("instruction")
        if command is None and event["stage"] == "instruction":
            command = event.get("data", {}).get("instruction")
        if command:
            self.motion(position, command)
        stage = event["stage"]
        if stage in OVERLAY_STAGES and (visual or stage == "failure"):
            self.overlay(position, stage, visual)

    def overlay(self, position, stage, visual):
        with self._lock:self._overlay(position,stage,visual)

    def _overlay(self, position, stage, visual):
        if "parallel_nozzle" in visual:
            key = ("worker", visual["parallel_nozzle"]["slot"])
        elif "substrate" in visual:
            key = ("substrate", visual["chunk"])
        else:
            key = stage
        self.overlays[key].append(position)

    def latest(self, key, target):
        with self._lock:
            positions = self.overlays.get(key, ())
            end = bisect_right(positions, target)
            return positions[end-1] if end else -1

    def overlay_keys(self):
        with self._lock:return tuple(self.overlays)

    def window(self, target, limit):
        with self._lock:
            command_end = bisect_right(self.positions, target)
            end = bisect_right(self.segments, command_end-1) if command_end else 0
            return command_end, max(0, end-limit), end

    def batches(self, start, end, size):
        # A VTK/NumPy view must never export the writer's resizable array
        # buffers. Snapshot only the requested viewport window under the lock,
        # then release it before yielding any actor data to the GUI thread.
        with self._lock:
            end=min(end,len(self.segments))
            if start>=end:return
            segments=np.array(self.segments[start:end],dtype=np.intp)
            first=int(segments.min())-1;last=int(segments.max())+1
            points=np.array(self.points[first*3:last*3],dtype=np.float64).reshape(-1,3)
            normals=np.array(self.normals[first*3:last*3],dtype=np.float64).reshape(-1,3)
            segments-=first
            styles=np.array(self.styles[start:end],dtype=np.uint8)
            keys=tuple(self.keys)
        for lo in range(start//size*size, end, size):
            a, b = max(start, lo), min(end, lo+size)
            if a >= b:
                continue
            ids = segments[a-start:b-start]
            selected_styles=styles[a-start:b-start]
            for style in np.unique(selected_styles):
                selected = ids[selected_styles == style]
                yield (a, b, int(style)), keys[style], points, selected, normals
