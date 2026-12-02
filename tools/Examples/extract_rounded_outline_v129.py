import gzip,json,glob,numpy as np,itertools
from sn_slicer.snapshot import StateReader
from sn_slicer.resume_index import decode_pages
from sn_slicer.audit import json_value
s=StateReader(glob.glob('runs/*/session.snlog')[0]);out='tests/Examples/fixtures/stress15_06_rounded_v129'
cp=s.event(14967)['data']; pages=[]; beads={}
for (seq,) in s.db.execute("select sequence from events where stage in ('resume_checkpoint','resume_edge_checkpoint') and sequence<=14967 order by sequence"):
 d=s.event_data(seq)[1];p=d.get('material_page')
 if p is not None:pages.append(p)
 for i,h,w in d.get('beads',[]):beads[i]=(h,w)
arr=decode_pages(pages);doc=s.state('document'); e=s.event(14982); pts=e['math']['points']; normals=e['math']['normals']; cmds=list(itertools.islice(s.instructions(),cp['instructions'])); print('prefix',len(cmds),[a.shape for a in arr]); records=[]
for seq, in s.db.execute("select sequence from events where sequence>14982 and sequence<19769 and stage='instruction' order by sequence"):
 event=s.event(seq); c=event['context'];
 if c.get('contour')==920:records.append(event['data']['instruction'])
print('recorded',len(records));
np.savez_compressed(out+'.npz', vertices=doc['vertices'], faces=doc['faces'],points=pts,normals=normals,**dict(zip(('centers','radii','bead_centers','bead_axes','bead_halves'),arr)))
cp.pop('material_page',None);cp.pop('beads',None)
with gzip.open(out+'.json.gz','wt') as f:json.dump(json_value(dict(run=s.run_id,source=doc['source'],sha256=doc['sha256'],machine=s.state('machine'),settings=s.state('settings'),checkpoint=cp,commands=cmds,beads=beads,recorded=records,classification=e['data'],context=e['context'])),f)
