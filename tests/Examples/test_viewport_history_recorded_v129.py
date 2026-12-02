"""Earlier recorded Stress15/06 snapshot; not the inaccessible latest run."""
from pathlib import Path
import numpy as np
from sn_slicer.replay_view import ReplayView
from sn_slicer.rendering import PathBatches


def test_recorded_toolpaths_survive_real_default_detail_limit():
    # 20261127T014847-e6f9c86f, v128; all 62,095 commands of the
    # recorded prefix, including translated recipes, decoded by StateReader.
    with np.load(Path(__file__).parent/'fixtures'/'viewport_stress15_06_v129.npz') as f:
        index=ReplayView()
        for position, point, normal, style in zip(f['positions'],f['points'],f['normals'],f['styles']):
            mode, group, kind, role = f['keys'][style]
            index.motion(int(position),dict(point=point,normal=normal,kind=str(kind),mode=str(mode),role=str(role)),interpolated=(mode=='interpolated'))
    _,start,end=index.window(int(index.positions[-1]),50000)
    assert start>0 and end>50000
    colors={mode:'black' for mode,group in index.keys}
    control=PathBatches(None,colors)
    control.seek(index,start,end)
    assert sum(control.counts().values())==50000
    assert sum(b['count'] for b in control.batches if b['mode']!='transition')==46775
    paths=PathBatches(None,colors,preserve_history=True)
    paths.seek(index,start,end)
    assert sum(b['count'] for b in paths.history)==start
    assert sum(paths.counts().values())==end
    # Every segment in both tiers has precisely its recorded endpoints.
    points=np.array(index.points).reshape(-1,3)
    for batch in paths._all_batches():
        a,b,style=batch['replay_key']
        ids=np.array(index.segments[a:b],dtype=int)[np.array(index.styles[a:b])==style]
        np.testing.assert_array_equal(batch['points'],points[np.column_stack((ids-1,ids))].reshape(-1,3))
    assert paths.retained==50000
    assert end==54969
    assert sum(b['count'] for b in paths.history if b['mode']!='transition')==3998
