"""Save a coherent completed-path prefix without changing the live worker."""
from pathlib import Path
import gzip
import json
import sys
import time

root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from sn_slicer.recovery import load_saved_slice
from sn_slicer.planner import Plan,Instruction
from sn_slicer.export import job_dict,save_replay
from sn_slicer.simulation import simulate_program

saved=load_saved_slice(root/'artifacts/quality_98/retry-storage/hook/resume.ffreplay')
journal=max((root/'artifacts/quality_98/resume-hook/hook').glob('*/events.jsonl'),key=lambda p:p.stat().st_mtime)
events=[];instructions=[];boundary=0
with journal.open(encoding='utf-8') as source:
    for line in source:
        if not line.endswith('\n'):break
        event=json.loads(line);events.append(event)
        if event['stage']=='instruction':
            data=event['data'];assert data['index']==len(instructions)
            instructions.append(Instruction(**data['instruction']))
        elif event['stage']=='resume_checkpoint':boundary=event['data']['instructions']
assert boundary>0
plan=Plan(saved.machine.model_dump(),saved.settings.model_dump(),saved.document.source,
          saved.document.digest,instructions[:boundary],complete=False,
          stats={'live_verified_prefix':True,'printer_export_blocked':True})
folder=root/'artifacts/quality_98/live-hook-output'/time.strftime('%Y%m%dT%H%M%S',time.gmtime())
folder.mkdir(parents=True)
with (folder/'events.jsonl').open('w',encoding='utf-8') as target:
    for event in events:
        if event['stage']=='instruction' and event['data']['index']>=boundary:break
        target.write(json.dumps(event,separators=(',',':'))+'\n')
with gzip.open(folder/'partial-program.json.gz','wt',encoding='utf-8') as target:
    json.dump(job_dict(plan),target,separators=(',',':'))
save_replay(folder/'partial.snreplay',saved.document,saved.machine,saved.settings,folder/'events.jsonl',plan)
result=simulate_program(plan,saved.document.mesh,pitch=.16)
result.mesh.export(folder/'partial-reconstruction.stl')
(folder/'metrics.json').write_text(json.dumps({'complete':False,'instructions':boundary,'metrics':result.metrics},indent=2))
print('PARTIAL OUTPUT',folder,'instructions',boundary,'IoU',result.metrics.get('similarity'),flush=True)
