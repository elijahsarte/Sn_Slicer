"""Isolated native TetGen invocation; no GUI or notebook globals are executed."""
import faulthandler
import json
from pathlib import Path
import sys
import traceback


def main():
    import numpy as np
    import tetgen
    folder=Path(sys.argv[1]);limit=int(sys.argv[2]);steiner_limit=int(sys.argv[3])
    faulthandler.enable(all_threads=True)
    try:
        with np.load(folder/'input.npz',allow_pickle=False) as data:
            vertices=np.array(data['vertices'],dtype=np.float64,order='C')
            faces=np.array(data['faces'],dtype=np.int32,order='C')
            holes=data.get('holes', np.empty((0, 3)))
        # ADAPTED from main.ipynb cell 2, lines 23-31: the same TetGen
        # conversion/invocation, moved into an isolated native worker.
        arg = sys.argv[4] if len(sys.argv)>4 else 'quality'
        scaled_unrefined = arg == 'scaled-unrefined'
        unrefined = arg in ('unrefined', 'merge-unrefined', 'scaled-unrefined')
        merge_unrefined = arg == 'merge-unrefined'
        normalized = arg in ('unrefined', 'normalized-quality')
        precise = arg == 'precise-quality'
        centered = normalized or precise or merge_unrefined or scaled_unrefined
        # Keep the original quality mode unchanged for compatible checkpoints.
        # Center and scale only the normalized/precise/scaled fallback modes so
        # TetGen's internal predicates do not depend on chunk placement or
        # near-coplanar mm-scale rounding.
        origin = vertices.mean(axis=0) if centered else np.zeros(3)
        if scaled_unrefined:
            extent = float(np.ptp(vertices, axis=0).max())
            scale = 0.1 if (np.isfinite(extent) and 0. < extent <= 1e4) else 1.
        else:
            scale = np.ptp(vertices,axis=0).max() if centered else 1.
            if centered and (not np.isfinite(scale) or scale <= 0):
                scale = 1.
        mesher=tetgen.TetGen((vertices-origin)/scale,faces)
        for point in (holes-origin)/scale:
            mesher.add_hole(point)
        # Additional explicit resource bound, not extracted from the notebook:
        # stop native refinement from adding excessive interior vertices before
        # the parent's cell-count check can ever run. Subsequent validity and
        # volume/inverse-map checks remain mandatory for this returned mesh.
        result=mesher.tetrahedralize(order=1,minratio=1.5,quality=not unrefined,
                                    nobisect=not (normalized or merge_unrefined or scaled_unrefined),quiet=True,
                                    steinerleft=steiner_limit,
                                    nomergefacet=normalized,
                                    epsilon=1e-12 if centered else 1e-8)
        nodes,cells=np.asarray(result[0])*scale+origin,np.asarray(result[1])
        if len(cells)>limit:
            response={'status':'cell_limit','count':len(cells),'limit':limit}
        else:
            np.savez(folder/'output.npz',points=nodes,cells=cells)
            response={'status':'ok'}
        (folder/'response.json').write_text(json.dumps(response),encoding='utf-8')
    except Exception as exc:
        traceback.print_exc()
        (folder/'response.json').write_text(json.dumps({'status':'error','message':str(exc)}),encoding='utf-8')


if __name__=='__main__':main()
