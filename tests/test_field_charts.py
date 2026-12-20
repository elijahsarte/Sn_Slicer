from types import SimpleNamespace
import numpy as np
import pytest
import trimesh
from sn_slicer.audit import Audit,PlanningError
from sn_slicer.config import Settings
from sn_slicer.chunks import Chunk
from sn_slicer.field import MappedPath
from sn_slicer.field_charts import prepare_field_chart,RigidChartField,chart_frames,attachment_frames
from sn_slicer.math3d import frame,transform_points


def source_chunk():
    mesh=trimesh.creation.box([2.,3.,4.])
    support=np.array([[-1.,0.,-2.],[1.,0.,-2.],[0.,1.,-1.5]])
    return Chunk('c',mesh,np.eye(4),'parent',support,substrate=trimesh.creation.box([4.,4.,4.]))


def test_rigid_chart_restores_source_points_normals_and_preserves_flow():
    matrix=frame([3.,4.,5.],[1.,2.,3.]);points=np.array([[1.,2.,3.],[2.,3.,4.]])
    mapped=MappedPath(points,np.tile([0.,0.,1.],(2,1)),np.array([.4,.5]),points+2,np.array([.7,.8]))
    field=SimpleNamespace(mesh=object(),active=True,map_path=lambda *a,**k:mapped)
    actual=RigidChartField(field,matrix).map_path(object())
    np.testing.assert_allclose(actual.points,transform_points(matrix,points))
    np.testing.assert_allclose(actual.normals,np.tile(matrix[:3,2],(2,1)))
    assert actual.volume_scales is mapped.volume_scales
    assert actual.thickness_scales is mapped.thickness_scales
    assert actual.source_points is mapped.source_points
    np.testing.assert_array_equal(mapped.points,points)


def test_fallback_transforms_real_substrate_and_keeps_source_and_budget(tmp_path,monkeypatch):
    c=source_chunk();original=c.mesh.vertices.copy();prior=c.substrate.vertices.copy();calls=[];settings=Settings(record_state=False)
    def build(mesh,settings,audit,support_points,substrate=None,**kwargs):
        calls.append((mesh,support_points,substrate,kwargs))
        if len(calls)==1:raise PlanningError('FIELD_SUBSTRATE_ORDER','Original chart rejected')
        matrix=chart_frames(c)[0][0]
        np.testing.assert_allclose(transform_points(matrix,mesh.vertices),original,atol=1e-14)
        np.testing.assert_allclose(transform_points(matrix,substrate.vertices),prior,atol=1e-14)
        np.testing.assert_allclose(transform_points(matrix,support_points),c.support_points,atol=1e-14)
        assert kwargs['_contact_mode']=='preserve'
        return SimpleNamespace(mesh=mesh,active=True)
    monkeypatch.setattr('sn_slicer.field_charts.RotationField',build);audit=Audit(settings,tmp_path)
    try:result=prepare_field_chart(c,settings,audit)
    finally:audit.close()
    assert isinstance(result,RigidChartField)
    assert calls[0][3]['_meshing_remaining'] is calls[1][3]['_meshing_remaining']
    np.testing.assert_array_equal(c.mesh.vertices,original)
    np.testing.assert_array_equal(c.substrate.vertices,prior)


@pytest.mark.parametrize('code',['FIELD_MESHER_TIME_LIMIT','FIELD_MESHER_PROCESS','FIELD_CELL_LIMIT','COLLISION'])
def test_non_geometry_failures_and_resource_bounds_are_preserved(tmp_path,monkeypatch,code):
    calls=[]
    def build(*args,**kwargs):calls.append(1);raise PlanningError(code,'Preserve this failure')
    monkeypatch.setattr('sn_slicer.field_charts.RotationField',build);audit=Audit(Settings(record_state=False),tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:prepare_field_chart(source_chunk(),audit.settings,audit)
        assert failure.value.code==code and len(calls)==1
    finally:audit.close()


def test_chart_search_is_bounded_and_keeps_geometry_failure(tmp_path,monkeypatch):
    c=source_chunk();calls=[]
    def build(*args,**kwargs):calls.append(1);raise PlanningError('FIELD_NORMAL_CHART','No accepted chart')
    monkeypatch.setattr('sn_slicer.field_charts.RotationField',build);audit=Audit(Settings(record_state=False),tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:prepare_field_chart(c,audit.settings,audit)
        assert len(calls)==1+len(chart_frames(c))<=14
        assert len(failure.value.details['rigid_chart_attempts'])==len(calls)
        assert failure.value.code=='FIELD_NORMAL_CHART'
    finally:audit.close()


def test_mixed_geometry_failures_are_not_reported_as_all_mesher_failures(tmp_path,monkeypatch):
    calls=[]
    def build(*args,**kwargs):
        calls.append(1)
        raise PlanningError('FIELD_DOMAIN_RECOVERY' if len(calls)%2 else 'FIELD_SUBSTRATE_ORDER','Rejected proposal',
                            mesh_variants=[{'trial': len(calls)}])
    monkeypatch.setattr('sn_slicer.field_charts.RotationField',build);audit=Audit(Settings(record_state=False),tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:prepare_field_chart(source_chunk(),audit.settings,audit)
        assert failure.value.code=='FIELD_CHART_SEARCH'
        assert failure.value.details['machine_printability']=='undetermined'
        assert not failure.value.details['kinematics_evaluated']
        records = failure.value.details['rigid_chart_attempts']
        assert [r['mesh_variants'][0]['trial'] for r in records] == list(range(1, len(calls)+1))
        assert {r['code'] for r in failure.value.details['rigid_chart_attempts']}=={'FIELD_DOMAIN_RECOVERY','FIELD_SUBSTRATE_ORDER'}
    finally:audit.close()


def test_chart_search_uses_existing_domain_after_native_time_limit(tmp_path, monkeypatch):
    calls = []

    def build(mesh, *args, **kwargs):
        cache = kwargs["_domain_cache"]
        calls.append(kwargs.get("_contact_mode"))
        if len(calls) == 1:
            cache[(0, 1, 2)] = object()
            kwargs["_meshing_remaining"][0] = 0.
            raise PlanningError("FIELD_MESHER_TIME_LIMIT", "Native limit")
        assert kwargs["_meshing_remaining"][0] == 0. and cache
        return SimpleNamespace(mesh=mesh, active=True)

    monkeypatch.setattr("sn_slicer.field_charts.RotationField", build)
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        chart = prepare_field_chart(source_chunk(), audit.settings, audit)
        assert isinstance(chart, RigidChartField)
        assert calls == [None, "preserve"]
    finally:
        audit.close()


def test_nearby_axis_does_not_hide_exact_tilt_of_real_parent_contact(tmp_path):
    angle = np.deg2rad(8.)
    normal = np.array([np.sin(angle), 0., np.cos(angle)])
    chart = frame([0., 0., 0.], normal)
    mesh = trimesh.creation.box([2., 2., 2.])
    mesh.apply_translation([0., 0., 1.])
    contact = transform_points(chart, mesh.vertices[mesh.vertices[:, 2] == 0.])
    mesh.apply_transform(chart)
    parent = trimesh.creation.box([4., 4., 2.])
    parent.apply_translation([0., 0., -1.])
    parent.apply_transform(chart)
    chunk = Chunk('branch', mesh, np.eye(4), 'root', contact, substrate=parent)
    audit = Audit(Settings(record_state=False), tmp_path)
    try:
        accepted = attachment_frames(chunk, audit.settings, audit, [(np.eye(4), 0.)])
        assert len(accepted) == 1
        fitted, extent_below = accepted[0]
        np.testing.assert_allclose(fitted[:3, 2], normal, atol=1e-12)
        assert extent_below < 1e-12
    finally:
        audit.close()


def test_chart_timeout_preserves_finished_variants_and_active_frame(tmp_path, monkeypatch):
    from sn_slicer import field_charts

    clock = [0.]
    monkeypatch.setattr(field_charts, 'monotonic', lambda: clock[0])
    attempts = [{'mode': 'unrefined', 'code': 'FIELD_DOMAIN_CONDITIONING', 'bad_cells': 1}]
    variants = [{'permutation': (0, 1, 2), 'code': 'FIELD_CELL_LIMIT', 'meshing_attempts': attempts}]

    def build(mesh, settings, audit, *args, **kwargs):
        if '_chart_to_source' not in kwargs:
            raise PlanningError('FIELD_FOLD', 'First proposal rejected', mesh_variants=variants)
        clock[0] = 2.
        audit.checkpoint()
        raise AssertionError('An expired field search must stop')

    monkeypatch.setattr(field_charts, 'RotationField', build)
    settings = Settings(record_state=False, field_search_time_limit=1, allow_planar_fallback=False)
    audit = Audit(settings, tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:
            prepare_field_chart(source_chunk(), settings, audit)
        assert failure.value.code == 'FIELD_SEARCH_TIME_LIMIT'
        details = failure.value.details
        assert details['phase'] == 'geometry_preparation'
        assert details['machine_printability'] == 'undetermined'
        assert details['active_frame'] == 0
        assert details['rigid_chart_attempts'] == [
            {'frame': 'original', 'code': 'FIELD_FOLD', 'mesh_variants': variants}]
    finally:
        audit.close()
