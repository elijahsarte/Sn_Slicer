"""Compact random-access index for the viewport, independent of printer recovery."""
from array import array
from bisect import bisect_right
from collections import defaultdict
from math import dist
import threading

import numpy as np
from .instruction_blocks import deferred, event_blocks, interpolated_motion, last_record, records
from .rendering import PathBatches


OVERLAY_STAGES = ("machine", "chunk", "attachment", "rotation_field", "deformation",
                  "classify", "support_proposal", "deposition_support", "assumed_substrate",
                  "parallel_worker", "prepared_path", "failure", "collision")


def event_endpoint(event):
    command = event.get('visual', {}).get('instruction')
    if command is None and event['stage'] == 'instruction':
        command = event.get('data', {}).get('instruction')
    if command is None:
        blocks = event_blocks(event)
        if blocks:
            command = last_record(blocks[-1])
    return command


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

    def motion(self, position, command, *, interpolated=False):
        with self._lock:
            self._motion(position, command, interpolated)

    def _motion(self, position, command, interpolated):
        point = command["point"]
        if self.previous is not None and dist(self.previous, point) > 1e-7:
            mode = PathBatches.motion_mode(command, interpolated)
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
        if deferred(event):
            return
        visual = event.get("visual", {})
        blocks = event_blocks(event)
        if blocks:
            for block in blocks:
                for command in records(block):
                    self._motion(position, command, bool(block['layer_step']))
            return
        stage = event["stage"]
        if stage == 'chunk_complete' and event.get('data', {}).get('already_indexed'):
            return
        command = event_endpoint(event)
        if command:
            self._motion(position, command, interpolated_motion(event))
        if stage in OVERLAY_STAGES and (visual or stage == "failure"):
            self.overlay(position, stage, visual)

    def overlay(self, position, stage, visual):
        with self._lock:self._overlay(position,stage,visual)

    def _overlay(self, position, stage, visual):
        if "parallel_preparation" in visual:
            worker = visual["parallel_preparation"]
            key = ("worker", worker["slot"])
            if worker.get('action') == 'start':
                # Replay seeks need the active chunk's actual source sample,
                # not just its latest worker-progress label.
                self.overlays[("worker_start", worker["slot"])].append(position)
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

    def worker_history(self, slot, target, limit=64):
        """Recover both a worker's true start geometry and recent paths.

        A slot can be reassigned to later chunks.  Never merge geometry across
        two distinct jobs, and never extrapolate a state not in the event log.
        """
        with self._lock:
            starts = self.overlays.get(('worker_start', slot), ())
            index = bisect_right(starts, target)
            start = starts[index - 1] if index else 0
            events = self.overlays.get(('worker', slot), ())
            lo, hi = bisect_right(events, start - 1), bisect_right(events, target)
            tail = list(events[max(lo, hi - limit):hi])
            if index and (not tail or tail[0] != start):
                return [start, *tail]
            return tail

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
