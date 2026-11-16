"""Finish the requested retries one model workload at a time."""
from pathlib import Path
import json
import subprocess
import sys
import time
import shutil

root=Path(__file__).resolve().parents[1];base=root/'artifacts/quality_98'
previous=base/'resume-hook/hook/result.json'
while not previous.exists():time.sleep(2)
def run(batch,cases,resume=None):
    while shutil.disk_usage(base).free<100_000_000:
        (base/'serial_status.json').write_text(json.dumps({'status':'waiting for disk space','batch':batch}))
        time.sleep(10)
    command=[sys.executable,str(root/'tools/benchmark_examples.py'),'--output',str(base/batch),
             '--only',*cases,'--workers','1','--seconds','7200','--sim-seconds','1200',
             '--segment-seconds','600','--meshing-seconds','300','--recoverable','--pitch','0.16']
    if resume:command+=['--resume',str(resume)]
    else:command+=['--profile',str(root/'examples/stress_15/profiles/01.json'),
                   '--preflight','--chunk-depth','6','--field-max-cells','100000']
    (base/'serial_status.json').write_text(json.dumps({'status':'running','batch':batch,'cases':cases}))
    with (base/(batch+'.console.txt')).open('w',encoding='utf-8') as log:
        subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=True)
source=base/'resume-hook/hook/resume.snreplay'
if not source.exists():source=base/'live-hook-output/20261107T004927/partial.snreplay'
if not (base/'serial-hook/hook/result.json').exists():
    run('serial-hook',['hook'],source)
mushroom_recovery = base/'serial-mushroom/mushroom/recovered.snreplay'
if not (base/'serial-mushroom/mushroom/result.json').exists():
    if mushroom_recovery.exists():
        run('serial-mushroom-recovered',['mushroom'],mushroom_recovery)
    else:
        run('serial-mushroom',['mushroom'],base/'retry-storage/mushroom/resume.ffreplay')
run('serial-rest',[*(f'stress-{i:02d}' for i in range(3,16)),
                   'benchy upsidedown tilted','hybrid-hooked_keyway'])
for script in ('tools/summarize_quality_98.py','outputs/quality_98_20261106/build_workbook.py'):
    subprocess.run([sys.executable,str(root/script)],cwd=root,check=True)
subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
                str(root/'outputs/quality_98_20261106/recalculate_render.ps1')],cwd=root,check=True,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
(base/'serial_status.json').write_text(json.dumps({'status':'all retry attempts finished; report refreshed'}))
