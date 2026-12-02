"""Permanent regression checks of length-relative deposition on recorded geometry."""
import json,os,subprocess,sys
from pathlib import Path
import pytest
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def invoke(script,tmp_path,*args):
    result=subprocess.run([sys.executable,str(HERE/script),str(tmp_path),*args],cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},capture_output=True,text=True,timeout=300)
    assert result.returncode==0,result.stdout+result.stderr
    return result.stdout

@pytest.mark.parametrize('factor',[.005,.025])
@pytest.mark.parametrize('earlier,edges,intervals',[(False,7,15),(True,14,35)])
def test_recorded_horn_scaled_tolerance(tmp_path,earlier,edges,intervals,factor):
    output=invoke('calibrate_position_v133.py',tmp_path,'--factor',str(factor),*(['--earlier'] if earlier else []))
    data=json.loads(next(line[len('CALIBRATION '):] for line in output.splitlines() if line.startswith('CALIBRATION {')))
    assert data['edges']==edges and data['intervals']==intervals
    assert abs(data['total_error_pct'])<.1
    assert data['min_move_ratio']>=.95-1e-9 and data['max_move_ratio']<=1.05+1e-9
    assert data['max_relative_sample_deviation']<=factor+1e-8
    if not earlier:assert data['worst_edge_error_pct']<.001

@pytest.mark.parametrize('factor',[.005,.025])
def test_short_move_reacquires_shared_vertex_without_mutating_prefix(tmp_path,factor):
    assert 'SEAM VERIFIED' in invoke('check_scaled_seam_v133.py',tmp_path,str(factor))
