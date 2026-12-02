"""CPU-only replay-index/batch benchmarks on a recorded prefix; no GUI timing."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
from types import ModuleType

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from sn_slicer.rendering import PathBatches
from sn_slicer.replay_view import ReplayView


def benchmark(cls,index,targets,history):
    colors={mode:'black' for mode,group in index.keys}
    first=[];incremental=[];saved=None
    for _ in range(7):
        paths=cls(None,colors,**({'preserve_history':True} if history else {}))
        t=time.perf_counter()
        _,start,end=index.window(targets[0],50000);paths.seek(index,start,end)
        first.append(time.perf_counter()-t)
        t=time.perf_counter()
        for target in targets[1:]:
            _,start,end=index.window(target,50000);paths.seek(index,start,end)
        incremental.append(time.perf_counter()-t)
        batches=[*getattr(paths,'history',()),*paths.batches]
        saved={'segments':sum(b['count'] for b in batches),
               'deposition_segments':sum(b['count'] for b in batches if b['mode']!='transition'),
               'recent_detail':paths.retained,
               'batch_coordinate_normal_bytes':sum(b['points'].nbytes+(0 if b['normals'] is None else b['normals'].nbytes) for b in batches)}
    return {**saved,'initial_median_ms':1000*statistics.median(first),'incremental_median_ms':1000*statistics.median(incremental),
            'initial_samples_ms':[1000*t for t in first],'incremental_samples_ms':[1000*t for t in incremental]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--original-rendering',type=Path,required=True);a=p.parse_args()
    # Original rendering imports PyVista eagerly. The benchmark never creates
    # a mesh or actor; permit loading only its pure batch/index operations.
    try: import pyvista
    except ImportError: sys.modules['pyvista']=ModuleType('pyvista')
    spec=importlib.util.spec_from_file_location('original_rendering',a.original_rendering)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    with np.load(ROOT/'tests/Examples/fixtures/viewport_stress15_06_v129.npz') as f:
        index=ReplayView()
        for position, point, normal, style in zip(f['positions'],f['points'],f['normals'],f['styles']):
            mode, group, kind, role=f['keys'][style]
            index.motion(int(position),dict(point=point,normal=normal,kind=str(kind),mode=str(mode),role=str(role)),interpolated=mode=='interpolated')
    positions=list(dict.fromkeys(index.positions[-1024:])); targets=[positions[i] for i in np.linspace(0,len(positions)-1,25,dtype=int)]
    print(json.dumps({'run':'20261127T014847-e6f9c86f','targets':targets,'baseline':benchmark(old.PathBatches,index,targets,False),
                      'history':benchmark(PathBatches,index,targets,True)},indent=2))

if __name__=='__main__': main()
