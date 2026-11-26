"""Length-aware boundary evidence and coherent deposition-mode assignment.

This classifier is new code, not a notebook extraction. The volumetric
neighbour regularization adapted from main.ipynb cell 4, lines 111-216 lives
in field.py; the notebook does not infer CAD intent from polygonal contours.
"""

from .performance import timed
from dataclasses import dataclass, field

import numpy as np
from shapely import line_locate_point, points as geometry_points
from shapely.geometry import LineString


@dataclass
class ContourIntent:
    curved: bool
    confidence: float
    reason: str
    turns: np.ndarray
    curved_vertices: np.ndarray
    segment_rotary: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    evidence: dict = field(default_factory=dict)


def _runs(mask, closed):
    if not len(mask):
        return []
    indices = np.arange(len(mask))
    cuts = np.flatnonzero(mask[1:] != mask[:-1])+1
    if not len(cuts):
        return [indices]
    groups = [indices[a:b] for a,b in zip(np.r_[0,cuts],np.r_[cuts,len(mask)])]
    if closed and len(groups) > 1 and mask[0] == mask[-1]:
        groups = [np.r_[groups[-1], groups[0]], *groups[1:-1]]
    return [g for g in groups if len(g)]


@timed('contours.classify')
def classify_contour(points, intent="auto", tolerance=0.04, smoothing=True, smoothing_length=1.5):
    """Infer strategy without moving mesh or path vertices.

    Measure signed turning and physical length, not a fixed vertex count.
    Explicit intent wins. Smooth rings keep one rotary strategy; small mode
    islands/gaps are consolidated by length. Persistent corners survive.
    """
    points = np.asarray(points, dtype=float)
    xy = points[:, :2]
    count = max(0, len(xy)-1)
    result = ContourIntent(False, 1., "Straight segment", np.zeros(len(xy)), np.zeros(len(xy), bool), np.zeros(count, bool))
    if intent != "auto":
        result.curved = intent == "curved"
        result.segment_rotary[:] = result.curved
        result.curved_vertices[:] = result.curved
        result.reason = "Explicit design intent"
        return result
    if len(xy) < 3:
        return result
    closed = np.linalg.norm(xy[0]-xy[-1]) < 1e-7
    line = LineString(xy)
    if line.length < tolerance:
        return result
    # Simplify evidence only: deposition keeps all original coordinates.
    simple = np.asarray(line.simplify(max(1e-7, tolerance*.15)).coords)
    if closed:
        simple = simple[:-1]
    if len(simple) < 3:
        return result
    edges = np.diff(np.vstack((simple, simple[0])) if closed else simple, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    unit_edges = edges/np.maximum(lengths[:, None], 1e-12)
    before, after = (np.roll(unit_edges, 1, axis=0), unit_edges) if closed else (unit_edges[:-1], unit_edges[1:])
    turns = np.degrees(np.arctan2(before[:, 0]*after[:, 1]-before[:, 1]*after[:, 0], np.sum(before*after, axis=1)))
    gentle = (np.abs(turns) > .03) & (np.abs(turns) < 28)
    coherent = np.zeros(len(turns), bool)
    # Long, finely tessellated arcs are evidence even when each turn is tiny.
    for sign in (-1, 1):
        mask = gentle & (np.sign(turns) == sign)
        for run in _runs(mask, closed):
            if mask[run[0]] and len(run) >= 4 and abs(turns[run].sum()) >= 12:
                coherent[run] = True
    edge_modes = (coherent | np.roll(coherent, -1)) if closed else (np.r_[False, coherent] | np.r_[coherent, False])
    perimeter = float(lengths.sum())
    turn_total = float(np.abs(turns).sum())
    fraction = float(np.abs(turns[coherent]).sum()/max(turn_total, 1e-12))
    sharp = np.abs(turns) >= 40
    raw_modes = edge_modes.copy()
    if smoothing:
        if closed and not sharp.any() and fraction >= .8:
            edge_modes[:] = True
        else:
            for run in _runs(raw_modes, closed):
                if not closed and (run[0] == 0 or run[-1] == len(raw_modes)-1):
                    continue
                if lengths[run].sum() <= smoothing_length:
                    prior, following = (run[0]-1) % len(raw_modes), (run[-1]+1) % len(raw_modes)
                    if raw_modes[prior] == raw_modes[following]:
                        edge_modes[run] = raw_modes[prior]
    # Every projected edge receives the same result in a homogeneous mode
    # contour. No GEOS nearest-point traversal is needed in that case.
    if np.all(edge_modes == edge_modes[0]):
        modes = np.full(count, edge_modes[0], dtype=bool)
    else:
        evidence_line = LineString(np.vstack((simple, simple[0])) if closed else simple)
        cumulative = np.cumsum(lengths)
        modes = np.empty(count, dtype=bool)
        # The Shapely 2 ufunc invokes the same GEOS projection as .project,
        # but avoids per-vertex Python geometry construction/dispatch.
        for start in range(0, count, 4096):
            stop = min(start+4096, count)
            midpoints = (xy[start:stop]+xy[start+1:stop+1])/2
            distances = line_locate_point(evidence_line, geometry_points(midpoints))
            indices = np.minimum(np.searchsorted(cumulative, distances, side="right"), len(edge_modes)-1)
            modes[start:stop] = edge_modes[indices]
    curved = bool(np.any(modes) and np.count_nonzero(coherent) >= 4)
    result.curved = curved
    result.confidence = fraction if curved else 1-float(np.mean(gentle))
    result.reason = "Coherent turning measured along boundary" if curved else "Straight edges, persistent corners, or alternating turning"
    result.turns, result.curved_vertices, result.segment_rotary = turns, coherent, modes
    result.evidence = {"closed": closed, "perimeter": perimeter, "curved_turn_fraction": fraction,
                       "sharp_corners": int(sharp.sum()), "smoothing": smoothing,
                       "raw_rotary_length": float(lengths[raw_modes].sum()), "rotary_length": float(lengths[edge_modes].sum())}
    return result


def local_intent(point, settings):
    for region in reversed(settings.intent_regions):
        if np.all(point >= np.asarray(region.minimum)) and np.all(point <= np.asarray(region.maximum)):
            return region.intent
    return settings.intent
