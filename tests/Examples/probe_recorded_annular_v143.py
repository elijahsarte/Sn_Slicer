import numpy as np,trimesh,json,time
from sn_slicer.annular_chart import *
from sn_slicer.config import Settings
from functools import lru_cache
from pathlib import Path
P=Path(__file__).parent/"fixtures"
D=json.loads((P/"recorded_annular_v143.json").read_text());A=np.load(P/"recorded_annular_v143.npz")
s=Settings.model_validate(D['settings'])
F=trimesh.Trimesh(A['vertices'],A['faces'],process=False);B=trimesh.Trimesh(A['core_vertices'],A['core_faces'],process=False)
f=fit_attachment(A['contact'],.03);cc=D['chart'];c=RadialChart(f,cc['low'],cc['high'],cc['zlo']-f.origin[2],cc['zhi']-f.origin[2],s)
print('chart',c.N,c.low,c.high,c.step,c.period,flush=True)
fsec=lru_cache(maxsize=128)(RadialSections(c,F));bsec=lru_cache(maxsize=128)(RadialSections(c,B))
source=lambda r:fsec(r).difference(bsec(r))
r,m,v=layer_sections(c,source,bsec,s);print('volume',v,'exact',F.volume-B.volume,'miss',[(j,g.area,g.bounds) for j,g in m],flush=True);w=localized_wedge(c,m,s.line_width);print('wedge',None if w is None else w[:3],flush=True)
if w:
 r,m,v=layer_sections(c,source,bsec,s,mask=w[3],cutoff=w[2]);print('post',v,[(j,g.area) for j,g in m],flush=True)
