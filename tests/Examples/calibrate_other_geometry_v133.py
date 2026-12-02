"""Run existing actual-geometry example harnesses under an explicit tolerance factor.
No production settings or previous regression expectations are mutated.
"""
from pathlib import Path
import sys, runpy
from sn_slicer.config import Settings
factor=float(sys.argv[1]);script=sys.argv[2];directory=sys.argv[3]
original=Settings.model_validate
@classmethod
def calibrated(cls, *args, **kwargs):
    return original(*args, **kwargs).model_copy(update={'segment_position_tolerance_factor':factor})
Settings.model_validate=calibrated
file=Path(__file__).resolve().parent/script
sys.argv=[str(file),directory,'independent',*sys.argv[4:]]
print('CALIBRATION FACTOR',factor,script,flush=True)
runpy.run_path(str(file),run_name='__main__')
