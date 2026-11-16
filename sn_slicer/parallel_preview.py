"""Colored nozzle previews for concurrent chunk path preparation."""
import time

import numpy as np
import pyvista as pv

from .math3d import frame


COLORS = ("#d03d56", "#2964d8", "#15926e", "#bb7012", "#8748c1", "#007b91", "#b732a0", "#676b17")
SWEEP_SECONDS = .28


class ParallelPreview:
    def __init__(self, plotter):
        self.plotter = plotter
        self.tracks = {}
        self.frozen_at = None

    def remove(self, slot):
        track = self.tracks.pop(slot)
        for key in ("nozzle", "trail"):
            if track.get(key) is not None:
                self.plotter.remove_actor(track[key], render=False)
        if not self.tracks:
            self.plotter.remove_actor("parallel-preview-label", render=False)

    def clear(self):
        self.frozen_at = None
        for slot in list(self.tracks):
            self.remove(slot)

    def ingest(self, update):
        slot = update.get("slot")
        if not isinstance(slot, int) or not 0 <= slot < len(COLORS):
            return
        track = self.tracks.get(slot)
        chunk = update.get("chunk")
        action = update.get("action")
        now = time.monotonic()
        if action == "done":
            if track and track["chunk"] == chunk:
                # Let the last preview sweep finish even when a short worker
                # completes between two viewport frames.
                track["expires"] = max(now, track["started"]+SWEEP_SECONDS)
            return
        if action not in ("start", "path"):
            return
        try:
            points = np.asarray(update.get("points"), dtype=float)
            up = np.asarray(update.get("up"), dtype=float)
        except (TypeError, ValueError):
            return
        if (points.ndim != 2 or points.shape[1] != 3 or not 1 <= len(points) <= 96
                or not np.isfinite(points).all() or up.shape != (3,)
                or not np.isfinite(up).all() or not np.any(up)):
            return
        if track and track["chunk"] != chunk:
            self.remove(slot)
            track = None
        if track is None:
            if not self.tracks:
                self.plotter.add_text("PARALLEL PATH PREVIEW", position="upper_right", font_size=9,
                                      color="#50687d", name="parallel-preview-label", render=False)
            cone = pv.Cone(center=(0, 0, 1.5), direction=(0, 0, -1), height=3, radius=.85, resolution=20)
            nozzle = self.plotter.add_mesh(cone, color=COLORS[slot], name=f"parallel-nozzle-{slot}",
                                          reset_camera=False, render=False)
            track = self.tracks[slot] = {"nozzle": nozzle, "chunk": chunk}
        if len(track.get("points", ())) > 1 and now-track["started"] < SWEEP_SECONDS:
            track["pending"] = (points, up)
        else:
            self.set_path(track, points, up, now)

    @staticmethod
    def set_path(track, points, up, now):
        track.update(points=points, up=up, started=now, expires=None, pending=None,
                     distances=np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])

    def redraw(self, bed, now, visible=True):
        if self.frozen_at is not None:
            now = self.frozen_at
        bed = np.eye(4) if bed is None else bed
        label = self.plotter.renderer.actors.get("parallel-preview-label")
        if label is not None:
            label.SetVisibility(visible)
        for slot, track in list(self.tracks.items()):
            if track["pending"] is not None and now-track["started"] >= SWEEP_SECONDS:
                finished = track["expires"] is not None
                self.set_path(track, *track["pending"], now)
                if finished:
                    track["expires"] = now+SWEEP_SECONDS
            elif track["expires"] is not None and now > track["expires"]:
                self.remove(slot)
                continue
            points, distances = track["points"], track["distances"]
            fraction = np.clip((now-track["started"])/SWEEP_SECONDS, 0., 1.)
            distance = distances[-1]*fraction
            tip = [np.interp(distance, distances, axis) for axis in points.T]
            track["nozzle"].user_matrix = bed @ frame(tip, track["up"])
            track["nozzle"].visibility = visible
            trail = track.get("trail")
            if distance > 0:
                index = np.searchsorted(distances, distance, side="left")
                path = pv.lines_from_points(np.vstack((points[:index], tip)))
                if trail is None:
                    trail = track["trail"] = self.plotter.add_mesh(path, color=COLORS[slot], line_width=3,
                        name=f"parallel-path-{slot}", reset_camera=False, render=False)
                else:
                    trail.mapper.dataset = path
                trail.user_matrix = bed
                trail.visibility = visible
            elif trail is not None:
                trail.visibility = False
