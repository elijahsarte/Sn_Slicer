"""Benchmark actual chronological collision witnesses using an explicit exact AABB index.
No native R-tree performance or Boolean-geometry claim. Run with PYTHONPATH=."""
import json,sys,time,statistics
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sn_slicer.collision import CollisionWorld
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.support import MaterialSupport,bead_extent
from sn_slicer.performance import Performance,_active
F=Path(__file__).resolve().parents[2]/'tests/Examples/fixtures/stress04_edge18_material_order_v125.json'
class ExactIndex:
    def __init__(self,c,a,h):
        e=bead_extent(a,h);self.lo=c-e;self.hi=c+e
    def intersection(self,b):return iter(np.flatnonzero(((self.lo<=b[3:])&(self.hi>=b[:3])).all(axis=1)))
def main():
    d=json.loads(F.read_text());m=Machine.model_validate(d['machine']);s=Settings.model_validate(d['settings']);k=Kinematics(m);a=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None);target=np.asarray(d['target']);z=np.load(F.with_suffix('.npz'));poses=[k.forward(q) for q in z['joints']];worlds=[]
    for nc,nb in (d['prefix_sizes'],d['terminal_sizes']):
        w=CollisionWorld(k,s,a);c,r=z['centers'][:nc],z['radii'][:nc];bc,ba,bh=z['bead_centers'][:nb],z['bead_axes'][:nb],z['bead_halves'][:nb];w.centers.extend(c);w.radii.extend(r);w._include_material(c,r);w._index_pending();mat=MaterialSupport(s,None,bead_index=ExactIndex(bc,ba,bh));mat.beads.extend(zip(bc,ba,bh));w.register_material_geometry(mat);worlds.append(w)
    samples=[]
    for repeat in range(6):
        perf=Performance('.',write_files=False);token=_active.set(perf);t=time.perf_counter()
        try:results=[[w.check_pose(p,target) for p in poses] for w in worlds];elapsed=time.perf_counter()-t
        finally:_active.reset(token)
        assert all(r.clear for r in results[0]);assert all(not r.clear and r.pair==tuple(d['recorded_pair']) for r in results[1]);samples.append({'seconds':elapsed,'operations':perf._rows(perf.operations,int(elapsed*1e9))})
    out={'median_s':statistics.median(x['seconds'] for x in samples[1:]),'samples':samples,'pose_checks':2*len(poses),'prefix_sizes':d['prefix_sizes'],'terminal_sizes':d['terminal_sizes']};Path(sys.argv[1]).write_text(json.dumps(out,indent=2));print(out['median_s'],flush=True)
if __name__=='__main__':main()
