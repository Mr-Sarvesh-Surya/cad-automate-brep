"""Unit & API tests for the Interactive CAD Inspector (tessellator + FastAPI)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.Interface import Interface_Static
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

from cad_automate.features import extract_assembly_features
from cad_automate.loading import load_assembly
from cad_automate.viz import create_app, tessellate_assembly


def _write_colored_xcaf_assembly(path: Path) -> Path:
    """Create a 2-part XCAF STEP assembly with distinct native RGB colors."""
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    # Part 1: slotted block colored red
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -10.0, 0.0), 30.0, 20.0, 20.0).Shape()
    slot_cut = BRepPrimAPI_MakeBox(gp_Pnt(-5.0, -15.0, 12.0), 10.0, 30.0, 15.0).Shape()
    slotted = BRepAlgoAPI_Cut(block, slot_cut).Shape()
    p1_label = st.AddShape(slotted, False)
    TDataStd_Name.Set_s(p1_label, TCollection_ExtendedString("RedSlotBlock"))
    ct.SetColor(p1_label, Quantity_Color(0.85, 0.15, 0.15, Quantity_TOC_RGB), XCAFDoc_ColorSurf)

    # Part 2: pin cylinder colored blue
    pin = BRepPrimAPI_MakeCylinder(4.0, 25.0).Shape()
    p2_label = st.AddShape(pin, False)
    TDataStd_Name.Set_s(p2_label, TCollection_ExtendedString("BluePin"))
    ct.SetColor(p2_label, Quantity_Color(0.15, 0.35, 0.90, Quantity_TOC_RGB), XCAFDoc_ColorSurf)

    root = st.NewShape()
    TDataStd_Name.Set_s(root, TCollection_ExtendedString("ColoredAsm"))
    st.AddComponent(root, p1_label, TopLoc_Location())
    t2 = gp_Trsf()
    t2.SetTranslation(gp_Vec(40.0, 0.0, 0.0))
    st.AddComponent(root, p2_label, TopLoc_Location(t2))
    st.UpdateAssemblies()

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    assert writer.Transfer(doc, STEPControl_AsIs)
    assert writer.Write(str(path))
    return path


def test_xcaf_colors_and_tessellator_payload(tmp_path: Path):
    step_file = _write_colored_xcaf_assembly(tmp_path / "colored_asm.step")
    loaded = load_assembly(step_file)
    extraction = extract_assembly_features(loaded.parts)
    payload = tessellate_assembly(loaded, extraction)

    assert payload["stats"]["part_count"] == 2
    assert len(payload["meshes"]) == 2
    assert len(payload["tree"]) == 1
    assert payload["tree"][0]["name"] == "ColoredAsm"

    by_name = {m["part_name"]: m for m in payload["meshes"]}
    assert "RedSlotBlock" in by_name
    assert "BluePin" in by_name

    # Native XCAF colors survived into per-face mesh payloads
    red_faces = by_name["RedSlotBlock"]["faces"]
    blue_faces = by_name["BluePin"]["faces"]
    assert len(red_faces) == 10
    assert len(blue_faces) == 3

    assert red_faces[0]["color"] is not None
    assert red_faces[0]["color"][0] > 0.7 and red_faces[0]["color"][2] < 0.3

    assert blue_faces[0]["color"] is not None
    assert blue_faces[0]["color"][2] > 0.7 and blue_faces[0]["color"][0] < 0.3

    # Every tessellated face has valid vertices, normals, and triangle indices
    for m in payload["meshes"]:
        for f in m["faces"]:
            assert len(f["positions"]) >= 9
            assert len(f["normals"]) == len(f["positions"])
            assert len(f["indices"]) >= 3
            assert len(f["indices"]) % 3 == 0

    # Slotted block has both convex and concave B-Rep edge segments
    slot_edges = by_name["RedSlotBlock"]["edges"]
    assert len(slot_edges["convex"]) > 0
    assert len(slot_edges["concave"]) > 0


def test_inspector_fastapi_endpoints(tmp_path: Path):
    step_file = _write_colored_xcaf_assembly(tmp_path / "demo_asm.step")
    app = create_app(workspace_root=tmp_path, cache_dir=tmp_path / "cache")
    client = TestClient(app)

    # Index HTML serves cleanly
    resp_index = client.get("/")
    assert resp_index.status_code == 200
    assert "CAD Auto-Mating Inspector" in resp_index.text

    # Workspace discovery finds the synthetic STEP file
    resp_files = client.get("/api/workspace-files")
    assert resp_files.status_code == 200
    files = resp_files.json()["files"]
    assert any(f["name"] == "demo_asm.step" for f in files)

    # Load by path
    resp_load = client.post(
        "/api/load-path",
        json={"paths": [str(step_file)], "unify_faces": True},
    )
    assert resp_load.status_code == 200
    data = resp_load.json()
    assert data["stats"]["part_count"] == 2
    assert data["stats"]["face_count"] == 13
    assert "timings_s" in data

    # Load via file upload
    with step_file.open("rb") as fh:
        resp_up = client.post(
            "/api/load-upload",
            files=[("files", ("demo_asm.step", fh, "application/octet-stream"))],
            data={"unify_faces": "true"},
        )
    assert resp_up.status_code == 200
    assert resp_up.json()["stats"]["face_count"] == 13
