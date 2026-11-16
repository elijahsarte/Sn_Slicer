import os

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.prepared_cache import PreparedCache,geometry_modules
from sn_slicer.snapshot import StateLog
from sn_slicer.terminal_recovery import latest_session,process_stamp,write_marker


def test_completed_preparation_reuse_rejects_changed_content_and_geometry(tmp_path):
    settings=Settings()
    first=tmp_path/'first';(first/'prepared').mkdir(parents=True)
    path=first/'prepared/chunk-001.snpaths';path.write_bytes(b'complete prepared payload')
    chunk=Chunk('chunk-001',trimesh.creation.box(),np.eye(4))
    cache=PreparedCache(settings,first);cache.record(chunk,path)
    second=tmp_path/'second';(second/'prepared').mkdir(parents=True)
    recovery=PreparedCache(settings,second,first/'session.snlog')
    target=second/'prepared/chunk-001.snpaths'
    assert recovery.reuse(chunk,target)
    assert target.read_bytes()==path.read_bytes()
    path.write_bytes(b'corrupted payload')
    assert not recovery.reuse(chunk,target)
    path.write_bytes(b'complete prepared payload')
    chunk.mesh.apply_translation([.01,0,0])
    assert not recovery.reuse(chunk,target)


def test_geometry_dependency_closure_preserves_field_dependencies_without_motion_modules():
    names={path.stem for path in geometry_modules()}
    assert {'field','field_normals','field_spacing','deformation','conventional','gap_fill','meshing_worker'}<=names
    assert not {'planner','wrist','kinematics','recovery','gui'}&names


def test_terminal_discovery_distinguishes_interruption_live_pid_and_completion(tmp_path):
    folder=tmp_path/'20261113T000000-example';folder.mkdir()
    state=StateLog(folder/'session.snlog');state.set_state('document',{'source':'example.stl'});state.close()
    record={'status':'interrupted','job_key':'matching'}
    write_marker(folder,record)
    assert latest_session(tmp_path,'matching')==folder/'session.snlog'
    record.update(status='active',pid=os.getpid(),process_stamp=process_stamp(os.getpid()))
    write_marker(folder,record)
    with pytest.raises(PlanningError,match='still running'):latest_session(tmp_path,'matching')
    record['status']='complete';write_marker(folder,record)
    assert latest_session(tmp_path,'matching') is None
