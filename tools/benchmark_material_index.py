"""Controlled legacy/forest index timing on the same insertion/query stream."""
from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from sn_slicer.collision import CollisionWorld


class LegacyIndex:
    """Reference copied from collision.py before revision .14; not notebook code."""
    def __init__(self):
        self.centers=[];self.radii=[];self.tree=None;self._indexed=0;self._points=np.empty((0,3));self._radii=np.empty(0);self.build_points=0
    def nearby(self,center,radius):
        if len(self.centers)-self._indexed>=128 or (self.tree is None and self.centers):
            self._points=np.asarray(self.centers);self._radii=np.asarray(self.radii);self.tree=cKDTree(self._points)
            self._indexed=len(self.centers);self.build_points+=self._indexed
        indices=self.tree.query_ball_point(center,radius) if self.tree is not None else []
        points=self._points[indices];radii=self._radii[indices]
        if len(self.centers)>self._indexed:
            tail=np.asarray(self.centers[self._indexed:]);mask=np.linalg.norm(tail-center,axis=1)<=radius
            points=np.vstack((points,tail[mask]));radii=np.r_[radii,np.asarray(self.radii[self._indexed:])[mask]]
        return points,radii


def main():
    rng=np.random.default_rng(405);points=rng.uniform([-20,-20,0],[20,20,8],(65536,3));radii=rng.uniform(.1,.3,len(points))
    queries=rng.uniform([-20,-20,0],[20,20,8],(len(points)//128,8,3))
    results=[];counts=[]
    for name in ('legacy','forest'):
        if name=='legacy':index=LegacyIndex();lookup=index.nearby
        else:
            index=CollisionWorld.__new__(CollisionWorld);index.centers=[];index.radii=[];index._indexed=0;index._index_blocks={};index.index_build_points=0;lookup=index._nearby
        start=time.process_time();wall=time.perf_counter();hits=[]
        for i,offset in enumerate(range(0,len(points),128)):
            index.centers.extend(points[offset:offset+128]);index.radii.extend(radii[offset:offset+128])
            for center in queries[i]:hits.append(len(lookup(center,.7)[0]))
        counts.append(hits)
        results.append({'method':name,'cpu_seconds':time.process_time()-start,'wall_seconds':time.perf_counter()-wall,
                        'points_built':index.build_points if name=='legacy' else index.index_build_points})
    assert counts[0]==counts[1]
    report={'points':len(points),'batch':128,'queries_per_batch':8,'seed':405,'all_query_counts_identical':True,'results':results,
            'cpu_speedup':results[0]['cpu_seconds']/results[1]['cpu_seconds']}
    destination=ROOT/'artifacts/quality_98/material-index-benchmark.json'
    destination.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
