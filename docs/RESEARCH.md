# Library research and selection

Research conducted October 29–30, 2026. The application is written in Python; numerical and GUI libraries use their native compiled backends. Adding libraries without a specific role would make deployment and behavior harder to verify, so the implementation uses the following focused stack.

| Library | Role and reason | Primary reference |
| --- | --- | --- |
| NumPy | Arrays, affine transforms, determinants, SVD and barycentric algebra | [Linear algebra](https://numpy.org/doc/stable/reference/routines.linalg.html) |
| SciPy | Bounded inverse kinematics, sparse field solves, rotations, spatial indexing | [least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html), [Rotation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.html) |
| Trimesh | Common mesh formats, sectioning, connected bodies, proximity and boolean dispatch | [Mesh API](https://trimesh.org/trimesh.html), [Proximity implementation](https://github.com/mikedh/trimesh/blob/main/trimesh/proximity.py) |
| Shapely / GEOS | Nested cross-section polygons, perimeter offsets and clipped infill | [Manual](https://shapely.readthedocs.io/en/stable/manual.html) |
| Manifold3D | Solid intersection/difference for exact mesh-based chunk extraction | [Manifold documentation](https://manifoldcad.org/docs/html/) |
| TetGen | Tetrahedral domain for the original notebook's rotation-field approach | [Python API](https://tetgen.pyvista.org/api.html) |
| NetworkX | Supporting-cell shortest paths and connectivity | [Multi-source Dijkstra](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.shortest_paths.weighted.multi_source_dijkstra.html) |
| PySide6 Essentials | Native desktop GUI, background-worker signals and event loop | [Qt threading](https://doc.qt.io/qtforpython-6.10/overviews/qtdoc-threads-qobject.html) |
| PyVista / VTK / PyVistaQt | Interactive meshes, field arrows, printer animation and preserved camera controls during work | [PyVista](https://pyvista.org/), [PyVistaQt](https://qt.pyvista.org/) |
| OpenCascade through OCP (CAD extra) | STEP, IGES and BREP import and controlled tessellation | [OCCT meshing](https://occt3d.com/dev/doc/overview/html/occt_user_guides__mesh.html), [STEP translation](https://github.com/Open-Cascade-SAS/OCCT/blob/master/dox/user_guides/step/step.md), [OCP](https://github.com/CadQuery/OCP) |
| Pydantic | Typed, finite, validated machine and slicing profiles | [Pydantic](https://docs.pydantic.dev/latest/) |
| Rtree | Accelerates Trimesh proximity queries | [Rtree](https://rtree.readthedocs.io/en/latest/) |
| meshio / lxml | Additional mesh ecosystem and XML-based interchange dependencies | [meshio](https://github.com/nschloe/meshio), [lxml](https://lxml.de/) |
| pytest / pytest-qt | Numerical, integration and native GUI verification | [pytest-qt](https://pytest-qt.readthedocs.io/en/latest/) |
| scikit-image | Deterministic medial-axis proposals for narrow intended-solid gaps; GEOS subsequently verifies full-segment clearance | [medial_axis](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.medial_axis) |

The optional conventional engines are invoked as separate installed executables; their code is not bundled into the Python application. [PrusaSlicer's CLI documentation](https://github.com/prusa3d/PrusaSlicer/wiki/Command-Line-Interface/7cc20b4b1b317f0a16bde1858769da0620392036) specifies `prusa-slicer-console.exe` on Windows. [CuraEngine](https://github.com/Ultimaker/CuraEngine) is also supported through an explicit definition/profile path. Actual availability and CLI compatibility depend on the installed engine version.

Full CadQuery was evaluated, but direct OCP readers avoid bringing CAD-authoring solvers and a second UI stack into an importer. The `cadquery-ocp-novtk` distribution avoids an ABI dependency on a different VTK version than the renderer. Trimesh's [FCL collision interface](https://trimesh.org/trimesh.collision.html) was evaluated; the cross-platform default instead uses conservative component envelopes and deposited-bead occupancy, and explicitly labels swept checks as sampled. This is a limitation, not equivalent to continuous FCL collision certification.

Related research: [Modeling of non-planar slicer for improved surface quality in material extrusion 3D printing](https://arxiv.org/abs/2411.07225) considers decomposition between planar and nonplanar regions. It provides background; no code was copied from the paper.

Alternate travel routing follows the bidirectional tree construction in Kuffner and LaValle's [RRT-Connect (ICRA 2000)](https://www.clear.rice.edu/comp450/papers/kuffner_lavalle_00.pdf). This implementation uses a deterministic random seed and finite budgets; every accepted edge and shortcut passes the application's sampled collision checker. It does not establish global trajectory optimality.

Deployment must account for each dependency's license. Qt/PySide, TetGen, OpenCascade and external slicers have different obligations; the project does not relicense these dependencies.

The 0.2 UI uses Qt's [QAbstractTableModel](https://doc.qt.io/qtforpython-6/PySide6/QtCore/QAbstractTableModel.html) to read visible history rows from disk. Full-state saves use Python's standard [sqlite3 backup API](https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.backup), compressed JSON and non-pickle NumPy arrays, avoiding a second database dependency.
