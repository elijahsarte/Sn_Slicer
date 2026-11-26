"""Test the notebook's boundary-refinement policy on the actual failed domain."""
from pathlib import Path
import json
import numpy as np
import tetgen

root=Path(__file__).resolve().parents[2]
folder=root/'artifacts/quality_98/cdt-investigation'
with np.load(folder/'input.npz') as data:
    points=np.array(data['vertices']);faces=np.array(data['faces'],dtype=np.int32)
# main.ipynb cell 2, lines 23-31 invokes TetGen with defaults, which permit
# boundary bisection. Retain this program's refinement/cell budgets in the probe.
mesher=tetgen.TetGen(points,faces)
nodes,cells,*_=mesher.tetrahedralize(order=1,minratio=1.5,nobisect=False,quiet=True,steinerleft=10000)
edges=np.transpose(nodes[cells[:,1:]]-nodes[cells[:,0,None]],(0,2,1))
report={'cells':len(cells),'tetrahedral_volume':float(np.abs(np.linalg.det(edges)).sum()/6)}
(folder/'boundary-refinement-probe.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)
