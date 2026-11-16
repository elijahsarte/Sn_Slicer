"""OpenCascade B-rep import without the extra CAD authoring/UI dependencies.

Uses the official OCCT reader → incremental mesh → face triangulation APIs:
https://occt3d.com/dev/doc/overview/html/occt_user_guides__mesh.html
https://github.com/Open-Cascade-SAS/OCCT/blob/master/dox/user_guides/step/step.md
"""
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


def read_cad(path, chord_tolerance=0.02, angular_tolerance=0.08):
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
