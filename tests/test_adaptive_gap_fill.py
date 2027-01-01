import numpy as np
import pytest
import trimesh
from shapely.geometry import LineString,box
from shapely.ops import unary_union

from sn_slicer.audit import Audit,PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings,default_machine
from sn_slicer.conventional import conventional_paths,PathSegment
from sn_slicer.field import IdentityField
from sn_slicer.gap_fill import gap_paths
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from sn_slicer.preparation import chunk_paths,_write_chunk,read_paths
from sn_slicer.simulation import simulate_program
from sn_slicer.solid_boolean import boolean


def options(**values):
    return Settings(layer_height=.4,line_width=.45,walls=1,infill=1.,solid_layers=0,
                    record_state=False,record_replay=False,visual_enabled=False,**values)


def test_adaptive_segment_caps_stay_inside_exact_concave_target(tmp_path):
    target=unary_union([box(-3,-.16,3,.16),box(-.16,-2,.16,2)])
    settings=options(adaptive_gap_fill=True);audit=Audit(settings,tmp_path)
    try:paths=gap_paths(target,[],settings,audit)
    finally:audit.close()
    assert len(paths)>1
    for points,widths in paths:
        assert len(widths)==len(points)-1
        assert np.all(widths>=settings.line_width*settings.gap_min_width_ratio*(1-1e-8))
        for a,b,width in zip(points[:-1],points[1:],widths):
            footprint=LineString([a,b]).buffer(width/2,quad_segs=32)
            assert footprint.difference(target).area<1e-12


def thin_rib():
    base=trimesh.creation.box([2.,3.,.4]);base.apply_translation([0,0,.2])
    rib=trimesh.creation.box([7.,.32,.4]);rib.apply_translation([0,0,.2])
    return boolean([base,rib],'union')


def test_gap_fill_improves_real_saved_instruction_reconstruction(tmp_path):
    import json
    from sn_slicer.export import export_program,load_program
    mesh=thin_rib();metrics=[]
    for enabled in (False,True):
        settings=options(adaptive_gap_fill=enabled);audit=Audit(settings,tmp_path)
        try:plan=Planner(Document(mesh,'thin ribs','test',np.zeros(3)),default_machine(),settings,audit).run()
        finally:audit.close()
        assert plan.complete
        saved=load_program(export_program(plan,tmp_path/f'thin-{enabled}.snjob'))
        result=simulate_program(saved,mesh,pitch=.04)
        metrics.append(result.metrics['similarity'])
    (tmp_path/'comparison.json').write_text(json.dumps({'same_material_model':3,'baseline_iou':metrics[0],'adaptive_iou':metrics[1]}),encoding='utf-8')
    assert metrics[1]>metrics[0]+.12
    assert metrics[1]>.95
    assert metrics[1]>=.98


def test_gap_fill_respects_zero_infill_and_zero_skins(tmp_path):
    mesh=trimesh.creation.box([8.,8.,.4]);mesh.apply_translation([0,0,.2])
    settings=options(adaptive_gap_fill=True,hollow=False);settings.infill=0
    audit=Audit(settings,tmp_path)
    try:paths=list(conventional_paths(mesh,settings,audit,centered_sections=True))
    finally:audit.close()
    assert paths
    for p in paths:
        assert np.all(np.max(np.abs(p.points[:,:2]),axis=1)>3.)


def test_top_sampled_field_rib_receives_variable_width_paths(tmp_path):
    mesh=trimesh.creation.box([3.,.32,.8]);mesh.apply_translation([0,0,.4])
    settings=options(adaptive_gap_fill=True);audit=Audit(settings,tmp_path)
    try:
        omitted=list(conventional_paths(mesh,settings,audit))
        covered=list(conventional_paths(mesh,settings,audit,adaptive_gaps=True))
    finally:audit.close()
    assert not omitted
    assert {p.layer for p in covered}=={0,1}
    assert all(p.widths is not None for p in covered)
    assert all(np.all(p.widths<=.32+1e-10) for p in covered)
    assert {float(p.points[0,2]) for p in covered}=={.4,.8-1e-6}


def test_prepared_archives_preserve_adaptive_widths_exactly(tmp_path):
    mesh=thin_rib();settings=options(adaptive_gap_fill=True)
    chunk=Chunk('rib',mesh,np.eye(4));audit=Audit(settings,tmp_path)
    try:
        original=list(chunk_paths(chunk,settings,audit));_write_chunk(chunk,settings,audit,tmp_path/'rib.snpaths')
        cached=list(read_paths(tmp_path/'rib.snpaths'))
    finally:audit.close()
    assert len(original)==len(cached)
    assert any(p.widths is not None for p,_ in original)
    for (a,_),(b,_) in zip(original,cached):
        np.testing.assert_array_equal(a.points,b.points)
        if a.widths is None:assert b.widths is None
        else:np.testing.assert_array_equal(a.widths,b.widths)


def test_invalid_variable_width_is_rejected_before_motion(tmp_path):
    mesh=thin_rib();settings=options();audit=Audit(settings,tmp_path)
    try:
        planner=Planner(Document(mesh,'rib','test',np.zeros(3)),default_machine(),settings,audit)
        path=PathSegment(np.array([[0.,0.,.4],[1.,0.,.4]]),0,'wall',.4,widths=np.array([np.nan]))
        mapped=IdentityField(mesh).map_path(path.points,settings,audit)
        with pytest.raises(PlanningError) as failure:planner._plan_path(Chunk('rib',mesh,np.eye(4)),path,mapped,1.,0)
        assert failure.value.code=='INVALID_PATH_WIDTHS'
        assert not planner.plan.instructions
    finally:audit.close()


def test_failed_buffer_union_recovers_with_continuous_clearance(tmp_path, monkeypatch):
    from shapely.errors import GEOSException
    settings = options(adaptive_gap_fill=True)
    target = box(-3., -.4, 3., .4)
    previous = PathSegment(np.array([[-2.9,-.26,.4],[0.,-.26,.4],[2.9,-.26,.4]]), 0, 'wall', .4)
    line = LineString(previous.points[:, :2])
    def failed_overlay(_):
        raise GEOSException('test overlay failure')
    monkeypatch.setattr('sn_slicer.gap_fill.unary_union', failed_overlay)
    audit = Audit(settings, tmp_path)
    try:
        paths = gap_paths(target, [previous], settings, audit)
    finally:
        audit.close()
    assert paths
    for points, widths in paths:
        for a, b, width in zip(points, points[1:], widths):
            edge = LineString([a,b])
            assert target.covers(edge)
            assert edge.distance(target.boundary) >= width/2-1e-9
            assert edge.distance(line) >= (width+settings.line_width)/2-1e-9


def test_narrow_residual_strip_gets_one_minimum_width_bead_inside_target(tmp_path):
    # Two 0.45 mm beads leave a 0.15 mm strip in the middle of an 8 x 1 mm
    # target band.  The strip is too narrow for a clearance-bounded bead, but
    # a minimum-width (0.225 mm) bead fits wholly inside the target.
    settings=options(adaptive_gap_fill=True);audit=Audit(settings,tmp_path)
    target=box(-4.,.8,4.,1.8)
    previous=[PathSegment(np.array([[-4.,1.,.4],[4.,1.,.4]]),0,'wall',.4),
              PathSegment(np.array([[-4.,1.6,.4],[4.,1.6,.4]]),0,'wall',.4)]
    minimum=settings.line_width*settings.gap_min_width_ratio
    try:paths=gap_paths(target,previous,settings,audit)
    finally:audit.close()
    assert paths
    assert all(len(w)==len(p)-1 for p,w in paths)
    assert any(np.all(np.abs(w-minimum)<1e-9) for _,w in paths)
    for points,widths in paths:
        assert np.all(widths>=minimum*(1-1e-8))
        for a,b,width in zip(points[:-1],points[1:],widths):
            footprint=LineString([a,b]).buffer(width/2,quad_segs=32)
            assert footprint.difference(target).area<1e-10


def test_narrow_target_narrower_than_minimum_bead_is_not_widened_outside(tmp_path):
    settings=options(adaptive_gap_fill=True);audit=Audit(settings,tmp_path)
    target=box(-4.,1.,4.,1.2)  # 0.20 mm wide, below the 0.225 mm minimum
    try:paths=gap_paths(target,[],settings,audit)
    finally:audit.close()
    assert paths==[]


def test_narrow_ring_sliver_over_raster_budget_is_skipped_not_fatal(tmp_path):
    settings=options(adaptive_gap_fill=True);audit=Audit(settings,tmp_path)
    target=box(0.,0.,40.,40.).difference(box(.1,.1,39.9,39.9))  # 0.1 mm ring, 40 mm box
    try:paths=gap_paths(target,[],settings,audit)
    finally:audit.close()
    assert paths==[]


def test_tiny_tolerance_is_rejected_before_raster_integer_overflow(tmp_path):
    settings=options(chord_tolerance=1e-15);audit=Audit(settings,tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:gap_paths(box(0,0,4,.32),[],settings,audit)
        assert failure.value.code=='GAP_PIXEL_LIMIT'
    finally:audit.close()


def test_gap_work_limit_is_not_reported_as_machine_impossibility(tmp_path,monkeypatch):
    settings=options();events=[];audit=Audit(settings,tmp_path,events.append)
    try:
        planner=Planner(Document(thin_rib(),'rib','test',np.zeros(3)),default_machine(),settings,audit)
        def fail(*args,**kwargs):raise PlanningError('GAP_PIXEL_LIMIT','bounded gap work')
        monkeypatch.setattr(planner,'_run',fail)
        with pytest.raises(PlanningError):planner.run()
        status=next(e for e in events if e['stage']=='planning_status')
        assert status['data']['machine_printability']=='undetermined'
    finally:audit.close()


def test_legacy_replay_retains_disabled_gap_pass(tmp_path):
    import json,zipfile
    from sn_slicer.export import save_replay
    from sn_slicer.recovery import load_saved_slice
    mesh=thin_rib();settings=options();events=tmp_path/'events.jsonl';events.write_text('')
    source=save_replay(tmp_path/'current.snreplay',Document(mesh,'rib','test',np.zeros(3)),default_machine(),settings,events)
    legacy=tmp_path/'legacy.ffreplay'
    with zipfile.ZipFile(source) as original,zipfile.ZipFile(legacy,'w') as archive:
        for name in original.namelist():
            payload=original.read(name)
            if name=='manifest.json':
                metadata=json.loads(payload);metadata['settings'].pop('adaptive_gap_fill');payload=json.dumps(metadata).encode()
            archive.writestr(name,payload)
    assert Settings().adaptive_gap_fill
    assert not load_saved_slice(legacy).settings.adaptive_gap_fill
