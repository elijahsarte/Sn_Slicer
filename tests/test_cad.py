import pytest

from sn_slicer.geometry import load_document


def test_step_and_iges_roundtrip_preserve_solid(tmp_path):
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IGESControl import IGESControl_Writer
    shape = BRepPrimAPI_MakeBox(4, 5, 6).Shape()
    writer = STEPControl_Writer(); writer.Transfer(shape, STEPControl_AsIs)
    step = tmp_path/"box.step"; writer.Write(str(step))
    document = load_document(step)
    assert document.mesh.is_watertight
    assert document.mesh.volume == pytest.approx(120, rel=1e-4)
    iges = IGESControl_Writer("MM", 1); iges.AddShape(shape)
    path = tmp_path/"box.iges"; iges.Write(str(path))
    assert load_document(path).mesh.volume == pytest.approx(120, rel=1e-4)
