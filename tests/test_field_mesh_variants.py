import numpy as np
import pytest
import trimesh
from sn_slicer.audit import Audit,PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField
from sn_slicer.meshing import tetrahedralize_variant


def test_field_retries_geometry_and_keeps_one_native_allowance(tmp_path,monkeypatch):
    calls=[];allowances=[]
    def initialize(self,mesh,settings,audit,support,substrate,radial,fixed,permutation,remaining):
        calls.append(permutation);allowances.append(remaining);remaining[0]-=1
        if len(calls)<3:raise PlanningError('FIELD_NORMAL_CHART','A rejected chart')
        self.active=True
    monkeypatch.setattr(RotationField,'_initialize',initialize)
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:field=RotationField(trimesh.creation.box(),settings,audit)
    finally:audit.close()
    assert field.active and calls==[(0,1,2),(1,2,0),(2,0,1)]
    assert all(value is allowances[0] for value in allowances)
    assert allowances[0][0]==settings.field_meshing_time_limit-3


@pytest.mark.parametrize('code',['FIELD_MESHER_TIME_LIMIT','FIELD_MESHER_PROCESS','CANCELLED','FIELD_CELL_LIMIT'])
def test_resource_and_cancel_failures_are_not_retried(tmp_path,monkeypatch,code):
    calls=[]
    def initialize(self,*args):
        calls.append(1);raise PlanningError(code,'Preserve failure')
    monkeypatch.setattr(RotationField,'_initialize',initialize)
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:RotationField(trimesh.creation.box(),audit.settings,audit)
        assert failure.value.code==code and len(calls)==1
    finally:audit.close()


def test_exhaustion_retains_geometry_class_and_attempts(tmp_path,monkeypatch):
    def initialize(self,*args):raise PlanningError('FIELD_FOLD','No accepted chart',phase='geometry_preparation')
    monkeypatch.setattr(RotationField,'_initialize',initialize)
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:RotationField(trimesh.creation.box(),audit.settings,audit)
        assert failure.value.code=='FIELD_FOLD'
        assert len(failure.value.details['mesh_variants'])==3
    finally:audit.close()


def test_expired_native_budget_still_checks_cached_domains(tmp_path, monkeypatch):
    cached = {(1, 2, 0): object()}
    calls = []

    def initialize(self, mesh, settings, audit, support, substrate, radial, fixed,
                   permutation, remaining, domain_cache, transform):
        calls.append(permutation)
        assert domain_cache is cached and remaining == [0.]
        self.active = True

    monkeypatch.setattr(RotationField, "_initialize", initialize)
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        field = RotationField(trimesh.creation.box(), audit.settings, audit,
                              _meshing_remaining=[0.], _domain_cache=cached)
        assert field.active
        assert calls == [(1, 2, 0)]
    finally:
        audit.close()


def test_oversized_attachment_variant_keeps_other_proper_permutations(tmp_path, monkeypatch):
    calls = []

    def initialize(self, mesh, settings, audit, support, substrate, radial, fixed,
                   permutation, remaining, domain_cache, transform):
        calls.append(permutation)
        if len(calls) == 1:
            raise PlanningError('FIELD_CELL_LIMIT', 'This native proposal is oversized', count=70000, limit=50000)
        self.active = True

    monkeypatch.setattr(RotationField, '_initialize', initialize)
    audit = Audit(Settings(record_state=False), tmp_path)
    mesh = trimesh.creation.box()
    try:
        field = RotationField(mesh, audit.settings, audit, substrate=mesh.copy(), _domain_cache={})
        assert field.active
        assert calls == [(0, 1, 2), (1, 2, 0)]
    finally:
        audit.close()


@pytest.mark.parametrize('permutation',[(0,1,2),(1,2,0),(2,0,1)])
def test_library_permutation_restores_exact_source_coordinates(tmp_path,monkeypatch,permutation):
    mesh=trimesh.creation.box();original=mesh.vertices.copy();remaining=[120.];captured=[]
    def native(m,settings,audit,**kwargs):
        captured.append(m.vertices.copy());assert kwargs['_deadline']>0
        return m.vertices.copy(),np.array([[0,1,2,3]])
    monkeypatch.setattr('sn_slicer.meshing.tetrahedralize',native)
    audit=Audit(Settings(record_state=False),tmp_path)
    try:points,cells=tetrahedralize_variant(mesh,audit.settings,audit,permutation,remaining)
    finally:audit.close()
    np.testing.assert_array_equal(captured[0],original[:,permutation])
    np.testing.assert_array_equal(points,original)
    np.testing.assert_array_equal(mesh.vertices,original)
    assert cells.tolist()==[[0,1,2,3]] and remaining[0]<=120.


def test_rejection_summary_retains_permutation_specific_native_history(tmp_path, monkeypatch):
    def reject(self, mesh, settings, audit, support, substrate, radial, fixed, permutation, remaining):
        attempts = [{'mode': 'unrefined', 'code': 'FIELD_DOMAIN_CONDITIONING',
                     'bad_cells': 1 + permutation[0]}]
        raise PlanningError('FIELD_DOMAIN_CONDITIONING', 'Rejected mesh', meshing_attempts=attempts)

    monkeypatch.setattr(RotationField, '_initialize', reject)
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:
            RotationField(trimesh.creation.box(), audit.settings, audit)
        variants = failure.value.details['mesh_variants']
        assert [v['meshing_attempts'][0]['bad_cells'] for v in variants] == [1, 2, 3]
    finally:
        audit.close()
