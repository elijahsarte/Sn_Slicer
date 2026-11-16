import numpy as np
from sn_slicer.audit import Audit
from sn_slicer.config import Settings
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from test_analytic_wrist import rig
import trimesh
import pytest

def test_conventional_wrist_translation_uses_proven_geometric_and_time_lower_bound(tmp_path,monkeypatch):
    config=Settings(record_state=False,record_replay=False)
    audit=Audit(config,tmp_path)
    p=Planner(Document(trimesh.creation.box(),'cube','cube',np.zeros(3)),rig(),config,audit)
    p.q[2]=10
    p.current_point=np.array([0.,0.,10.])
    monkeypatch.setattr(p.kinematics,'solve',lambda *a,**k: (_ for _ in ()).throw(AssertionError('Proven dominated local IK alternatives')))
    try:
        candidates,_=next(p._deposition_candidate_groups(np.array([3.,2.,10.]),np.array([0.,0.,1.]),np.array([1.,0.,0.]),False))
        q=candidates[0].pose.q
        np.testing.assert_array_equal(q[3:],p.q[3:])
        points,_=p.kinematics.part_poses(p.q+(q-p.q)*np.linspace(0,1,9)[:,None])
        np.testing.assert_allclose(points,p.current_point+np.linspace(0,1,9)[:,None]*[3,2,0],atol=1e-12)
    finally:audit.close()

def test_field_preflight_runs_before_homogeneous_paths(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from sn_slicer.preparation import prepare_remaining
    from sn_slicer.audit import PlanningError
    root=SimpleNamespace(id='root',classification={'field':False},homogeneity=[object()])
    child=SimpleNamespace(id='child',classification={'field':True},homogeneity=[])
    called=[]
    def fail(chunk,*args):
        called.append(chunk.id)
        raise PlanningError('FIELD_DOMAIN_RECOVERY','Invalid boundary')
    monkeypatch.setattr('sn_slicer.preparation._write_chunk',fail)
    config=Settings(record_state=False,geometry_preflight=False)
    audit=Audit(config,tmp_path)
    try:
        with pytest.raises(PlanningError):prepare_remaining([root,child],config,audit,{})
        assert called==['child']
    finally:audit.close()

def test_native_access_violation_retries_same_boundary_with_volume_gate(tmp_path,monkeypatch):
    import subprocess
    from sn_slicer.meshing import tetrahedralize
    real=subprocess.Popen
    calls=[]
    class Crash:
        returncode=3221225477
        def poll(self):return self.returncode
    def start(command,**kwargs):
        calls.append(command)
        return Crash() if len(calls)==1 else real(command,**kwargs)
    monkeypatch.setattr(subprocess,'Popen',start)
    config=Settings(record_state=False)
    audit=Audit(config,tmp_path)
    mesh=trimesh.creation.box([2,3,4])
    try:
        points,cells=tetrahedralize(mesh,config,audit)
        assert len(calls)==2 and calls[-1][-1]=='unrefined'
        volume=np.abs(np.linalg.det(points[cells[:,1:]]-points[cells[:,0,None]])).sum()/6
        assert volume==pytest.approx(mesh.volume,rel=1e-12)
        assert list(audit.directory.glob('tetgen-failure-*.npz'))
    finally:audit.close()
