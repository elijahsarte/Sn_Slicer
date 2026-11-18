"""OpenCascade B-rep import without the extra CAD authoring/UI dependencies.

Uses the official OCCT reader → incremental mesh → face triangulation APIs:
https://occt3d.com/dev/doc/overview/html/occt_user_guides__mesh.html
https://github.com/Open-Cascade-SAS/OCCT/blob/master/dox/user_guides/step/step.md
"""
from functools import lru_cache
import numpy as np
import trimesh
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape


@lru_cache(maxsize=2)
def _native_shape(filename):
    """Keep exact OCCT topology; triangles are only a separate display product."""
    path=__import__('pathlib').Path(filename)
    suffix = path.suffix.lower()
    if suffix in (".step", ".stp"):
        from OCP.STEPControl import STEPControl_Reader
        reader = STEPControl_Reader()
    elif suffix in (".iges", ".igs"):
        from OCP.IGESControl import IGESControl_Reader
        reader = IGESControl_Reader()
    else:
        reader = None
    if reader is not None:
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise ValueError("OpenCascade could not read the CAD file")
        if not reader.TransferRoots():
            raise ValueError("CAD file has no transferable solid geometry")
        shape = reader.OneShape()
    else:
        shape = TopoDS_Shape()
        if not BRepTools.Read_s(shape, str(path), BRep_Builder()):
            raise ValueError("OpenCascade could not read the BREP file")
    return shape


def read_cad(path, chord_tolerance=0.02, angular_tolerance=0.08):
    shape=_native_shape(str(path))
    mesher = BRepMesh_IncrementalMesh(shape, chord_tolerance, False, angular_tolerance, True)
    if not mesher.IsDone():
        raise ValueError("CAD tessellation failed")
    vertices, triangles, surface_types = [], [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = (TopoDS.Face_s if hasattr(TopoDS, "Face_s") else TopoDS.Face)(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is not None:
            offset = len(vertices)
            transform = location.Transformation()
            for i in range(1, triangulation.NbNodes()+1):
                p = triangulation.Node(i).Transformed(transform)
                vertices.append((p.X(), p.Y(), p.Z()))
            reversed_face = face.Orientation() == TopAbs_REVERSED
            surface_type = str(BRepAdaptor_Surface(face).GetType())
            for i in range(1, triangulation.NbTriangles()+1):
                a, b, c = triangulation.Triangle(i).Get()
                triangles.append((offset+a-1, offset+(c if reversed_face else b)-1, offset+(b if reversed_face else c)-1))
                surface_types.append(surface_type)
        explorer.Next()
    mesh = trimesh.Trimesh(np.asarray(vertices), np.asarray(triangles), process=True)
    mesh.metadata.update(cad_surface_types=surface_types, cad_chord_tolerance=chord_tolerance, cad_angular_tolerance=angular_tolerance)
    return mesh


def native_section(filename, z, chord_tolerance=0.02):
    """Intersect original CAD B-rep curves directly with a mathematically exact plane.

    Points are evaluated by OCCT on the actual curves (including B-splines),
    not inferred from imported triangles or subsequently smoothed polylines.
    Adaptive chord deflection bounds the eventual polygon sampling. This is a
    2D *section generator*, not a claim that motion firmware executes NURBS.
    """
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Dir,gp_Pln,gp_Pnt
    from shapely.geometry import LineString
    from shapely.ops import polygonize,unary_union
    from shapely import set_precision
    from .geometry import polygons

    original=_native_shape(str(filename))
    section=BRepAlgoAPI_Section(original,gp_Pln(gp_Pnt(0,0,float(z)),gp_Dir(0,0,1)),False)
    section.Build()
    if not section.IsDone():
        raise ValueError('Exact CAD section intersection failed')
    edges=[]
    explorer=TopExp_Explorer(section.Shape(),TopAbs_EDGE)
    while explorer.More():
        curve=BRepAdaptor_Curve(TopoDS.Edge_s(explorer.Current()))
        samples=GCPnts_QuasiUniformDeflection(curve,max(1e-7,float(chord_tolerance)))
        if not samples.IsDone() or samples.NbPoints()<2:
            raise ValueError('Cannot resolve an analytic CAD section edge')
        points=[(samples.Value(i).X(),samples.Value(i).Y()) for i in range(1,samples.NbPoints()+1)]
        edges.append(LineString(points))
        explorer.Next()
    if not edges:
        return []
    # Imported STEP stitching tolerances are independent of polygon mesh size.
    grid=max(1e-8,min(1e-5,chord_tolerance*1e-3))
    graph=unary_union([set_precision(edge,grid) for edge in edges])
    faces=list(polygonize(graph))
    if not faces:
        raise ValueError('Exact CAD section has unclosed wires')
    # Keep the same even/odd material semantics as the mesh section fallback.
    faces.sort(key=lambda polygon:polygon.area,reverse=True)
    result=None
    for poly in faces:
        if poly.area<=grid*grid:continue
        # This parity works for nested holes, unlike union of nested regions.
        result=poly if result is None else result.symmetric_difference(poly)
    return polygons(result) if result is not None else []
