"""Bounded alternative attachment partition proposals; no acceptance shortcuts."""
from itertools import islice
import numpy as np

# Seven certified layouts at most, including a possible rejoining layout.
# Each retains its existing native meshing
# allowance, and cancellation is still checked at each proposal.
MAX_ATTACHMENT_LAYOUTS = 7


def bounded_attachment_trials(layouts, *, start=1):
    return enumerate(islice(layouts, MAX_ATTACHMENT_LAYOUTS-start+1), start)


def complementary_pair_plane(first, second, fraction):
    """A single plane between two distinct attachment roots, in source units."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    delta = second-first
    length = np.linalg.norm(delta)
    if not np.isfinite(length) or length < 1e-8 or not 0 < fraction < 1:
        raise ValueError('Distinct finite roots and an interior fraction required')
    normal = delta/length
    return normal, float(normal @ (first+fraction*delta))
