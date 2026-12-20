from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit,Cancelled,PlanningError
from sn_slicer.config import Settings
from sn_slicer.meshing import tetrahedralize


def test_reported_self_intersection_retains_boundary_and_retries_normalized(tmp_path,monkeypatch):
    import json
    real=subprocess.Popen;calls=[]
    class Reported:
        returncode=0
        def poll(self):return 0
    def start(command,**kwargs):
        if len(command) < 4 or Path(command[2]).name != 'meshing_worker.py':
            return real(command, **kwargs)
        calls.append(command)
        if len(calls)==1:
            (Path(command[3])/'response.json').write_text(json.dumps({'status':'error','message':'The input surface mesh contain self-intersections.'}))
            return Reported()
        return real(command,**kwargs)
    monkeypatch.setattr(subprocess,'Popen',start)
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    mesh=trimesh.creation.box([2,3,4])
    try:
        points,cells=tetrahedralize(mesh,settings,audit)
        assert len(calls)==2 and calls[1][-1]=='unrefined'
        report=next(audit.directory.glob('tetgen-report-*'))
        with np.load(report/'input.npz') as saved:
            np.testing.assert_array_equal(saved['vertices'],mesh.vertices)
            np.testing.assert_array_equal(saved['faces'],mesh.faces)
        assert np.abs(np.linalg.det(points[cells[:,1:]]-points[cells[:,0,None]])).sum()/6==pytest.approx(24.)
    finally:audit.close()


def test_isolated_native_tetrahedra_conserve_cube_volume(tmp_path):
    mesh=trimesh.creation.box([2,3,4]);settings=Settings(record_state=False)
    audit=Audit(settings,tmp_path)
    try:points,cells=tetrahedralize(mesh,settings,audit)
    finally:audit.close()
    edges=np.transpose(points[cells[:,1:]]-points[cells[:,0,None]],(0,2,1))
    assert np.abs(np.linalg.det(edges)).sum()/6==pytest.approx(mesh.volume,rel=1e-12)
    assert not list(audit.directory.glob('tetgen-*/input.npz'))


def test_native_tetrahedra_preserve_enclosed_void(tmp_path):
    outer = trimesh.creation.box([10., 10., 10.])
    inner = trimesh.creation.box([4., 4., 4.])
    inner.invert()
    shell = trimesh.util.concatenate((outer, inner))
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        points, cells = tetrahedralize(shell, audit.settings, audit)
        edges = points[cells[:, 1:]]-points[cells[:, 0, None]]
        volume = np.abs(np.linalg.det(edges)).sum()/6
        assert volume == pytest.approx(936.)
        assert not np.any(np.all(np.abs(points[cells].mean(axis=1)) < 2., axis=1))
    finally:
        audit.close()


@pytest.mark.parametrize('rejected',['cell_limit','volume'])
def test_rejected_domain_retries_same_boundary_without_raising_limits(tmp_path,monkeypatch,rejected):
    import json
    real=subprocess.Popen;inputs=[];commands=[]
    class Reported:
        returncode=0
        def poll(self):return 0
    def start(command,**kwargs):
        commands.append(command);folder=Path(command[3])
        with np.load(folder/'input.npz') as data:inputs.append((data['vertices'].copy(),data['faces'].copy()))
        if len(commands)==1:
            if rejected=='cell_limit':response={'status':'cell_limit','count':101,'limit':100}
            else:
                np.savez(folder/'output.npz',points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),cells=np.array([[0,1,2,3]]))
                response={'status':'ok'}
            (folder/'response.json').write_text(json.dumps(response));return Reported()
        return real(command,**kwargs)
    monkeypatch.setattr(subprocess,'Popen',start)
    settings=Settings(record_state=False,field_max_cells=100);audit=Audit(settings,tmp_path)
    try:
        points,cells=tetrahedralize(trimesh.creation.box(),settings,audit)
        assert len(commands)==2 and commands[1][-1]=='unrefined'
        assert commands[0][4]==commands[1][4]=='100'
        np.testing.assert_array_equal(inputs[0][0],inputs[1][0]);np.testing.assert_array_equal(inputs[0][1],inputs[1][1])
        assert np.abs(np.linalg.det(points[cells[:,1:]]-points[cells[:,0,None]])).sum()/6==pytest.approx(1.)
    finally:audit.close()


def test_measured_refinement_overflow_changes_later_variant_order_with_fallback(tmp_path, monkeypatch):
    import json
    from sn_slicer.meshing import MeshingAllowance, tetrahedralize_variant

    real = subprocess.Popen
    modes = []

    class Reported:
        returncode = 0

        def poll(self):
            return 0

    def start(command, **kwargs):
        modes.append(command[-1] if len(command) == 7 else 'quality')
        if len(modes) in {1, 3}:
            folder = Path(command[3])
            result = {'status': 'cell_limit', 'count': 101, 'limit': 100}
            (folder/'response.json').write_text(json.dumps(result), encoding='utf-8')
            return Reported()
        return real(command, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', start)
    settings = Settings(record_state=False, field_max_cells=100)
    audit = Audit(settings, tmp_path)
    allowance = MeshingAllowance(settings.field_meshing_time_limit)
    try:
        mesh = trimesh.creation.box()
        for permutation in ((0, 1, 2), (1, 2, 0)):
            points, cells = tetrahedralize_variant(mesh, settings, audit, permutation, allowance)
            volume = np.abs(np.linalg.det(points[cells[:, 1:]]-points[cells[:, 0, None]])).sum()/6
            assert volume == pytest.approx(mesh.volume)
        assert modes == ['quality', 'unrefined', 'unrefined', 'quality']
        assert allowance.quality_overflowed and 0. < allowance[0] < settings.field_meshing_time_limit
    finally:
        audit.close()


def test_native_exit_is_structured_and_parent_survives(tmp_path,monkeypatch):
    real=subprocess.Popen
    def exit_child(command,**kwargs):
        return real([sys.executable,'-c','import os; os._exit(42)'],**kwargs)
    monkeypatch.setattr(subprocess,'Popen',exit_child)
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:tetrahedralize(trimesh.creation.box(),settings,audit)
        assert failure.value.code=='FIELD_MESHER_PROCESS'
        assert failure.value.details['exit_code']==42
        assert Path(failure.value.details['native_diagnostic']).is_file()
    finally:audit.close()


def test_mesher_timeout_kills_child_and_cleans_temporary_input(tmp_path,monkeypatch):
    real=subprocess.Popen;children=[]
    def slow_child(command,**kwargs):
        process=real([sys.executable,'-c','import time; time.sleep(60)'],**kwargs);children.append(process);return process
    monkeypatch.setattr(subprocess,'Popen',slow_child)
    settings=Settings(record_state=False,field_meshing_time_limit=.01);audit=Audit(settings,tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:tetrahedralize(trimesh.creation.box(),settings,audit)
        assert failure.value.code=='FIELD_MESHER_TIME_LIMIT'
        assert all(c.poll() is not None for c in children)
        assert not list(audit.directory.glob('tetgen-*/input.npz'))
    finally:audit.close()


def test_native_mesh_can_be_cancelled_without_leaving_process(tmp_path,monkeypatch):
    real=subprocess.Popen;children=[]
    def slow_child(command,**kwargs):
        process=real([sys.executable,'-c','import time; time.sleep(60)'],**kwargs);children.append(process);return process
    monkeypatch.setattr(subprocess,'Popen',slow_child)
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path);audit.cancel.set()
    try:
        with pytest.raises(Cancelled):tetrahedralize(trimesh.creation.box(),settings,audit)
        assert all(c.poll() is not None for c in children)
    finally:audit.close()


@pytest.mark.parametrize('code',['FIELD_MESHER_PROCESS','FIELD_MESHER_TIME_LIMIT'])
def test_field_preserves_specific_mesher_failure_class(tmp_path,monkeypatch,code):
    from sn_slicer.field import RotationField
    def fail(*args,**kwargs):raise PlanningError(code,'Specific native mesher failure',marker=42)
    monkeypatch.setattr('sn_slicer.meshing.tetrahedralize',fail)
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:RotationField(trimesh.creation.box(),settings,audit)
        assert failure.value.code==code
        assert failure.value.details['marker']==42
    finally:audit.close()


@pytest.mark.parametrize('repeated',[False,True])
def test_nonzero_volume_rank_deficient_cells_retry_identical_boundary_without_cycles(tmp_path,monkeypatch,repeated):
    import json
    from scipy.spatial import Delaunay
    real=subprocess.Popen;commands=[];inputs=[]
    mesh=trimesh.creation.box();vertices=np.asarray(mesh.vertices)
    sliver=np.array([[.1,.1,.1],[.2,.1,.1],[.1,.2,.1],[.11,.11,np.nextafter(.1,1.)]])
    points=np.vstack((vertices,sliver));cells=np.vstack((Delaunay(vertices).simplices,np.arange(8,12)))
    assert np.linalg.det(sliver[1:]-sliver[0])!=0
    class Reported:
        returncode=0
        def poll(self):return 0
    def start(command,**kwargs):
        commands.append(command);folder=Path(command[3])
        with np.load(folder/'input.npz') as data:inputs.append((data['vertices'].copy(),data['faces'].copy()))
        if len(commands)==1 or repeated:
            np.savez(folder/'output.npz',points=points,cells=cells)
            (folder/'response.json').write_text(json.dumps({'status':'ok'}));return Reported()
        return real(command,**kwargs)
    monkeypatch.setattr(subprocess,'Popen',start)
    audit=Audit(Settings(record_state=False,field_max_cells=100),tmp_path)
    try:
        if repeated:
            with pytest.raises(PlanningError) as failure:tetrahedralize(mesh,audit.settings,audit)
            assert failure.value.code=='FIELD_DOMAIN_CONDITIONING'
            assert failure.value.details['machine_printability']=='undetermined'
        else:
            actual,tetra=tetrahedralize(mesh,audit.settings,audit)
            assert np.abs(np.linalg.det(actual[tetra[:,1:]]-actual[tetra[:,0,None]])).sum()/6==pytest.approx(1.)
        assert len(commands)==2 and commands[1][-1]=='normalized-quality'
        assert all(c[4]=='100' for c in commands)
        for v,f in inputs:
            np.testing.assert_array_equal(v,mesh.vertices);np.testing.assert_array_equal(f,mesh.faces)
        assert list(audit.directory.glob('tetgen-ill-conditioned-*.npz'))
    finally:audit.close()
