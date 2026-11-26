"""Queue this test behind the current hook retry to bound memory use."""
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
result=root/'artifacts/quality_98/resume-hook/hook/result.json'
while not result.exists():time.sleep(2)
command=[sys.executable,str(root/'tools/Examples/benchmark_examples.py'),
         '--output',str(root/'artifacts/quality_98/resume-mushroom'),'--only','mushroom',
         '--workers','1','--seconds','7200','--sim-seconds','1200','--segment-seconds','600',
         '--resume',str(root/'artifacts/quality_98/retry-storage/mushroom/resume.ffreplay'),'--pitch','0.1']
with (root/'artifacts/quality_98-resume-mushroom.txt').open('w',encoding='utf-8') as log:
    raise SystemExit(subprocess.call(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
