"""Recorded sphere population: compare KD-tree layouts and exact query sets."""
import json, time, statistics
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
F=Path(__file__).resolve().parents[2]/'tests/Examples/fixtures/stress04_arrival_prefix_v106.npz'
with np.load(F) as f:points=f['sphere_centers'];radii=f['sphere_radii']
rng=np.random.default_rng(109);queries=points[rng.integers(len(points),size=384)];radius=rng.uniform(.2,8,len(queries))+radii.max()
results={};reference=None
for compact,balanced,leaf in [(True,True,16),(True,False,16),(False,True,16),(False,False,16),(True,True,32),(True,False,32),(False,False,32),(False,False,64)]:
    times=[];qt=[]
    for _ in range(5):
        t=time.perf_counter();tree=cKDTree(points,compact_nodes=compact,balanced_tree=balanced,leafsize=leaf);times.append(time.perf_counter()-t)
        t=time.perf_counter();groups=tree.query_ball_point(queries,radius,return_sorted=True);qt.append(time.perf_counter()-t)
        if reference is None:reference=groups
        else:assert all(a==b for a,b in zip(reference,groups))
    results[str((compact,balanced,leaf))]={'build_ms':statistics.median(times)*1000,'query_ms':statistics.median(qt)*1000,'build_samples_s':times,'query_samples_s':qt}
print(json.dumps({'points':len(points),'queries':len(queries),'variants':results},indent=2))
