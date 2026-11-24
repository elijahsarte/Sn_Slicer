"""Geometry-only eligibility for terminal constant-section attached subdomains.

The eventual mesh partition is exact and volume-checked by core_staging;
this pure predicate selects a cut inside a fully proven homogeneous slab.
It never depends on a particular model, geometric primitive or axis count.
"""
import numpy as np


def terminal_prism_cut(regions, bounds, support_points, layer_height, surface_tolerance):
    low,high=map(float,bounds)
    h=float(layer_height)
    support=np.asarray(support_points,dtype=float)
    if h<=0 or high<=low:
        return None
    for region in sorted(regions,key=lambda r:r.bottom,reverse=True):
        if (region.top < high-surface_tolerance*4 or
                region.bottom < low+h*2 or
                region.top-region.bottom < h*5):
            continue
        cut=float(region.bottom+h)
        if cut >= high-h*3:
            continue
        if support.size and float(np.max(support[:,2])) >= cut-h*.5:
            continue
        return region,cut
    return None
