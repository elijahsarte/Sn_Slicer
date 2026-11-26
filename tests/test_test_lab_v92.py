"""Test the reporting layer independently of complete-model slicing."""
import cProfile
import pytest
import json
from pathlib import Path
from sn_slicer.testsuite_worker import profile_rows, group_for, _qualified_names
from sn_slicer.testsuite_gui import aggregate, same_mode, results, read_events, family
from sn_slicer.math3d import unit


@pytest.mark.no_profile
def test_profile_records_exact_function_invocations():
    p=cProfile.Profile();p.enable()
    for _ in range(12):unit([1.,2.,3.])
    p.disable();row=next(x for x in profile_rows(p) if x['operation']=='math3d.unit')
    assert row['calls']==12 and row['primitive']==12 and row['cumulative_s']>=row['self_s']>=0
    assert row['group']=='Kinematics / transforms'


def test_aggregate_groups_and_per_test_filters():
    op=dict(group='A',module='m',operation='f',calls=4,self_s=.5,cumulative_s=.7)
    a=[dict(event='test',node='a',operations=[op]),dict(event='test',node='b',operations=[op])]
    assert aggregate(a)['A']==[8,1.,1.4]
    assert aggregate(a,'module',{'b'})['m']==[4,.5,.7]
    assert not aggregate(a,selected=set())
    assert len(results(a))==2


def test_partial_json_line_is_ignored(tmp_path):
    p=tmp_path/'r.jsonl';p.write_text('{"event":"meta"}\n{"event":',encoding='utf-8')
    assert read_events(p)==[{'event':'meta'}]


def test_compare_requires_same_mode_and_model_inputs():
    a=[dict(event='meta',mode='run',profile=True)];b=[dict(event='meta',mode='run',profile=False)]
    assert not same_mode(a,b) and same_mode(a,a)
    c=[dict(event='meta',mode='model',profile=True),dict(event='model_inputs',input_fingerprint='1')]
    d=[dict(event='meta',mode='model',profile=True),dict(event='model_inputs',input_fingerprint='2')]
    assert same_mode(c,c) and not same_mode(c,d)


def test_qualified_method_names_survive_line_shifts(tmp_path):
    p=tmp_path/'a.py';p.write_text('class A:\n    def same(self): pass\nclass B:\n    def same(self): pass\n')
    m=_qualified_names(str(p));assert m[(2,'same')]=='A.same' and m[(4,'same')]=='B.same'


def test_model_workload_manifest_matches_source_regressions():
    root=Path(__file__).parent/'fixtures';m=json.loads((root/'model_workload_v92.json').read_text())['models'];s=json.loads((root/'model_sections_v91'/'manifest.json').read_text())
    assert len(m)==len(s)==25
    assert {r['sha256'] for r in m}=={r['sha256'] for r in s}
    assert all(r['layers']>=1 and r['plane_triangle_hits']>=0 and r['perimeter_samples_proxy']>=0 for r in m)
    cube=next(r for r in m if r['model']=='cube.stl');assert cube['triangles']==12 and cube['layers']==20 and cube['plane_triangle_hits']==160


def test_all_discovery_and_run_target_is_directory():
    from sn_slicer.testsuite_worker import selection_targets
    assert selection_targets(None)==(['tests'],None)


def test_explicit_selection_normalizes_windows_paths_and_rejects_escape(tmp_path):
    import pytest
    from sn_slicer.testsuite_worker import selection_targets
    file=tmp_path/'tests'/'Examples'/'test_demo.py';file.parent.mkdir(parents=True);file.touch()
    target, ids=selection_targets([r'tests\Examples\test_demo.py::test_x'],tmp_path)
    assert target==['tests/Examples/test_demo.py'] and ids=={'tests/Examples/test_demo.py::test_x'}
    for bad in ['tests','tests/../outside.py','/tests/test_demo.py','tests/missing.py']:
        with pytest.raises(ValueError):selection_targets([bad],tmp_path)
    assert selection_targets([],tmp_path)==([],set())


def test_example_family_uses_folder_not_model_name():
    assert family('tests/Examples/test_sample.py::test_any')=='Example-model regression'
    assert family('tests/test_general.py::test_any')=='General / other'


def test_math_path_resampling_is_not_classified_as_kinematics():
    assert group_for('math3d','resample')=='Contours / planar paths'
    assert group_for('math3d','resample.<genexpr>:144')=='Contours / planar paths'
    assert group_for('math3d','rotation')=='Kinematics / transforms'
