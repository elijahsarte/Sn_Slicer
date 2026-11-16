"""One-shot completion/report collection for the explicitly requested retries."""
from pathlib import Path
import json
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1];base=root/'artifacts/quality_98'
cases=[(f'stress-{i:02d}','long-retry' if i<3 else 'memory-retry') for i in range(1,16)]
cases += [('benchy upsidedown tilted','memory-retry'),('hybrid-hooked_keyway','memory-retry'),
          ('hook','resume-hook'),('mushroom','resume-mushroom')]
while True:
    rows=[]
    for case,batch in cases:
        folder=base/batch/case;result=folder/'result.json';progress=folder/'progress.json'
        row={'case':case,'directory':str(folder),'status':'queued'}
        try:
            if result.exists():
                data=json.loads(result.read_text(encoding='utf-8'))
                row.update(status='complete' if data.get('complete') else 'failed',
                           result=str(result),program=data.get('program'),
                           reconstruction=data.get('reconstruction'),failure=data.get('failure'))
            elif progress.exists():row.update(status='running',progress=json.loads(progress.read_text(encoding='utf-8')))
        except (OSError,ValueError):row['status']='reading update'
        rows.append(row)
    state={'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'cases':rows}
    target=base/'current_retry_status.json';temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(target)
    if all(r['status'] in ('complete','failed') for r in rows):break
    time.sleep(10)
flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
with (base/'retry-report-refresh.txt').open('w',encoding='utf-8') as log:
    for script in ('tools/summarize_quality_98.py','outputs/quality_98_20261106/build_workbook.py'):
        subprocess.run([sys.executable,str(root/script)],cwd=root,stdout=log,stderr=subprocess.STDOUT,
                       check=True,creationflags=flags)
    subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
                    str(root/'outputs/quality_98_20261106/recalculate_render.ps1')],cwd=root,
                    stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=flags)
