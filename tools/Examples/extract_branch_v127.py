"""Extract recorded branch witness from the supplied partial replay (no changes to runs)."""
import sys,types,importlib.util,glob,zipfile,io,gzip,json
from pathlib import Path
import numpy as np
import trimesh
if importlib.util.find_spec('manifold3d') is None:
    m=types.ModuleType('manifold3d')
    class Unavailable:
        def __init__(self,*a,**k):raise RuntimeError('Native meshing unavailable')
    m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
from sn_slicer.recovery import load_saved_slice
from sn_slicer.preparation import read_paths
from dataclasses import asdict
r=Path(glob.glob('runs/*/partial.snreplay')[0]); saved=load_saved_slice(r)
print('instructions',len(saved.instructions),'checkpoints',len(saved.checkpoints),flush=True)
for c in saved.checkpoints:
 if c.get('chunk')=='chunk-002' and c.get('contour') in (0,1,2,3,10,11,12,176,177):
  a=saved.at(c['instructions']); print(c['contour'],c['instructions'],len(a.instructions),len(a.beads),flush=True)
paths=list(read_paths(r.parent/'prepared/chunk-002.snpaths'))
with zipfile.ZipFile(r) as z:
    classifiers={}
    for l in z.open('events.jsonl'):
        e=json.loads(l);c=e.get('context',{})
        if e['stage']=='classify' and c.get('chunk')=='chunk-002':classifiers[c['contour']]=e
    model=z.read('model.npz')
for target in (1,177):
    before=next(c for c in saved.checkpoints if c.get('chunk')=='chunk-002' and c.get('contour')==target-1 and 'edge_position' not in c)
    after=next(c for c in saved.checkpoints if c.get('chunk')=='chunk-002' and c.get('contour')==target and 'edge_position' not in c)
    prefix=saved.at(before['instructions']); assert len(prefix.instructions)==before['instructions']
    path,mapped=paths[target];print('path',target,path.layer,path.role,path.points.shape,mapped.points.shape, 'classified',len(classifiers[target]['visual']['contour']),flush=True)
    from sn_slicer.math3d import transform_points
    frame=np.array(classifiers[target]['context']['chunk_frame']); vis=np.array(classifiers[target]['visual']['contour']); print('match',np.array_equal(transform_points(frame,mapped.points),vis), np.max(abs(transform_points(frame,mapped.points)-vis)) if vis.shape==mapped.points.shape else None)
    out=dict(source=saved.document.source,source_sha256=saved.document.digest,run=r.parent.name,revision='2026-11-26.125',machine=saved.machine.model_dump(),settings=saved.settings.model_dump(),chunk_frame=frame.tolist(),contour=target,checkpoint=prefix.checkpoint,commands=[asdict(x) for x in prefix.instructions],beads=prefix.beads,recorded=[asdict(x) for x in saved.instructions[before['instructions']:after['instructions']]],path=asdict(path),mapped=asdict(mapped))
    def tojson(x):return x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else None
    f=Path('tests/Examples/fixtures')/f'branch04_contour{target}_v127.json.gz'
    with gzip.open(f,'wt') as g:json.dump(out,g,default=tojson,separators=(',',':'))
Path('tests/Examples/fixtures/branch04_model_v127.npz').write_bytes(model)
