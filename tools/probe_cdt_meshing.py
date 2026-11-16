"""Investigate an alternate native meshing algorithm without changing production code."""
from pathlib import Path
import subprocess
import sys
import json

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if len(sys.argv)>1 and sys.argv[1]=='child':
    import tetgen
    original=tetgen.TetGen.tetrahedralize
    def alternate(self,*args,**kwargs):
        kwargs['cdt']=True
        return original(self,*args,**kwargs)
    tetgen.TetGen.tetrahedralize=alternate
    sys.argv=[sys.argv[0],*sys.argv[2:]]
    from sn_slicer.meshing_worker import main
    main()
else:
    import numpy as np
    from sn_slicer.audit import Audit
    from sn_slicer.config import Settings
    from sn_slicer.geometry import load_document
    from sn_slicer.chunks import decompose
    folder=ROOT/'artifacts/quality_98/cdt-investigation';folder.mkdir(exist_ok=True)
    settings=Settings(layer_height=.3,line_width=.45,max_chunk_depth=6,record_state=False,
                      record_replay=False,visual_enabled=False,log_level='WARNING')
    audit=Audit(settings,folder)
    try:chunks=decompose(load_document(ROOT/'examples/stress_15/01.stl').mesh,settings,audit)
    finally:audit.close()
    chunk=next(c for c in chunks if c.id=='chunk-002')
    np.savez(folder/'input.npz',vertices=chunk.mesh.vertices,faces=chunk.mesh.faces)
    with (folder/'native.txt').open('w') as log:
        process=subprocess.run([sys.executable,__file__,'child',str(folder),'200000','10000'],
            stdout=log,stderr=subprocess.STDOUT,timeout=300,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    report={'exit_code':process.returncode,'source_volume':chunk.mesh.volume}
    if (folder/'response.json').exists():report['response']=json.loads((folder/'response.json').read_text())
    if (folder/'output.npz').exists():
        with np.load(folder/'output.npz') as data:
            p,c=data['points'],data['cells'];edges=np.transpose(p[c[:,1:]]-p[c[:,0,None]],(0,2,1))
            report['tetrahedral_volume']=float(np.abs(np.linalg.det(edges)).sum()/6)
            report['cells']=len(c)
    (folder/'probe.json').write_text(json.dumps(report,indent=2));print(report)
