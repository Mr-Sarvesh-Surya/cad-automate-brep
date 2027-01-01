"""Unit tests for Module 1: STEP Loader & Assembly Tree Walker."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.Bnd import Bnd_Box
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Compound
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from cad_automate.loading import load_assemblies, load_assembly, load_step


# --------------------------------------------------------------------------
# Synthetic STEP fixture builders (OCP)
# --------------------------------------------------------------------------
def _set_name(label, text: str) -> None:
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(text))


def _make_location(
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = 0.0,
    rot_z_deg: float = 0.0,
) -> TopLoc_Location:
    trsf = gp_Trsf()
    if rot_z_deg != 0.0:
        trsf.SetRotation(
            gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)),
            math.radians(rot_z_deg),
        )
    t_trans = gp_Trsf()
    t_trans.SetTranslation(gp_Vec(tx, ty, tz))
    t_trans.Multiply(trsf)
    return TopLoc_Location(t_trans)


def _write_xcaf_assembly(path: Path) -> Path:
    """Create a nested XCAF assembly with a reused block prototype and a sub-assembly."""
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    # Prototype 1: 10x10x10 cube
    cube_shape = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
    cube_proto = st.AddShape(cube_shape, False)
    _set_name(cube_proto, "CubeProto")

    # Prototype 2: pin cylinder (r=3, h=20)
    pin_shape = BRepPrimAPI_MakeCylinder(3.0, 20.0).Shape()
    pin_proto = st.AddShape(pin_shape, False)
    _set_name(pin_proto, "PinProto")

    # Sub-assembly containing two instances of CubeProto
    sub_asm = st.NewShape()
    _set_name(sub_asm, "BlockPairSubAsm")
    c1 = st.AddComponent(sub_asm, cube_proto, _make_location(0.0, 0.0, 0.0))
    _set_name(c1, "Cube_A")
    c2 = st.AddComponent(sub_asm, cube_proto, _make_location(25.0, 0.0, 0.0, rot_z_deg=90.0))
    _set_name(c2, "Cube_B")

    # Top assembly containing sub_asm (shifted by +100 in Y) and PinProto
    root_asm = st.NewShape()
    _set_name(root_asm, "RootAssembly")
    st.AddComponent(root_asm, sub_asm, _make_location(0.0, 100.0, 0.0))
    p1 = st.AddComponent(root_asm, pin_proto, _make_location(50.0, 0.0, 0.0))
    _set_name(p1, "MainPin")

    st.UpdateAssemblies()

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    assert writer.Transfer(doc, STEPControl_AsIs)
    assert writer.Write(str(path))
    return path


def _write_split_bore_step(path: Path) -> Path:
    """Create a block with a cylindrical bore split into two half-cylinder faces."""
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    # Build two touching half-blocks (x in [-15, 0] and x in [0, 15]), fuse them,
    # and cut a central bore along Z -> creates split planar + half-cylinder faces.
    left = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -15.0, 0.0), 15.0, 30.0, 20.0).Shape()
    right = BRepPrimAPI_MakeBox(gp_Pnt(0.0, -15.0, 0.0), 15.0, 30.0, 20.0).Shape()
    block = BRepAlgoAPI_Fuse(left, right).Shape()

    # Cut two half-cylinders (from 0..pi and pi..2pi) so the bore is split into 2 faces
    ax = gp_Ax2(gp_Pnt(0.0, 0.0, -5.0), gp_Dir(0.0, 0.0, 1.0))
    half1 = BRepPrimAPI_MakeCylinder(ax, 5.0, 30.0, math.pi).Shape()
    ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, -5.0), gp_Dir(0.0, 0.0, 1.0), gp_Dir(-1.0, 0.0, 0.0))
    half2 = BRepPrimAPI_MakeCylinder(ax2, 5.0, 30.0, math.pi).Shape()
    cut1 = BRepAlgoAPI_Cut(block, half1).Shape()
    with_split_bore = BRepAlgoAPI_Cut(cut1, half2).Shape()

    writer = STEPControl_Writer()
    writer.Transfer(with_split_bore, STEPControl_AsIs)
    writer.Write(str(path))
    return path


def _write_flat_compound_step(path: Path) -> Path:
    """Create a flat STEP file containing two disconnected solids in one compound."""
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    b1 = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 10.0, 10.0, 10.0).Shape()
    b2 = BRepPrimAPI_MakeBox(gp_Pnt(50.0, 0.0, 0.0), 10.0, 10.0, 10.0).Shape()

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    builder.Add(compound, b1)
    builder.Add(compound, b2)

    writer = STEPControl_Writer()
    writer.Transfer(compound, STEPControl_AsIs)
    writer.Write(str(path))
    return path


def _bbox_center(shape) -> np.ndarray:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    return np.array(
        [
            (pmin.X() + pmax.X()) / 2.0,
            (pmin.Y() + pmax.Y()) / 2.0,
            (pmin.Z() + pmax.Z()) / 2.0,
        ]
    )


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_load_xcaf_assembly_tree_and_prototype_reuse(tmp_path: Path):
    step_file = _write_xcaf_assembly(tmp_path / "nested_asm.step")
    loaded = load_assembly(step_file)

    # Assembly tree structure: 1 root -> [BlockPairSubAsm (2 cubes), MainPin]
    assert len(loaded.roots) == 1
    root = loaded.roots[0]
    assert root.node_type == "assembly"
    assert root.name == "RootAssembly"
    assert len(root.children) == 2

    sub_asm = next(c for c in root.children if c.node_type == "assembly")
    assert sub_asm.name == "BlockPairSubAsm"
    assert len(sub_asm.children) == 2
    assert all(c.node_type == "part" for c in sub_asm.children)

    # Flat parts list: 3 placed instances total
    assert len(loaded.parts) == 3
    cubes = [p for p in loaded.parts if len(p.faces) == 6]
    pins = [p for p in loaded.parts if len(p.faces) == 3]
    assert len(cubes) == 2
    assert len(pins) == 1

    # Both cubes share the exact same prototype_id, but have distinct part_ids
    assert cubes[0].prototype_id == cubes[1].prototype_id
    assert cubes[0].part_id != cubes[1].part_id

    # Verify composed world transforms (sub_asm shifted +100 in Y):
    # Cube_A at (0, 100, 0) -> center (5, 105, 5)
    # Cube_B rotated +90 deg around Z then translated (25, 100, 0) -> x in [15,25], y in [100,110] -> center (20, 105, 5)
    centers = sorted((tuple(np.round(_bbox_center(c.shape), 3)) for c in cubes))
    assert centers == [(5.0, 105.0, 5.0), (20.0, 105.0, 5.0)]

    # Tree formatting includes root, sub-assembly, and all leaf parts
    tree_str = loaded.format_tree()
    assert "RootAssembly" in tree_str
    assert "BlockPairSubAsm" in tree_str
    assert "MainPin" in tree_str


def test_split_bore_unifies_to_single_logical_face(tmp_path: Path):
    step_file = _write_split_bore_step(tmp_path / "split_bore.step")

    raw_parts = load_step(step_file, unify_faces=False)
    unified_parts = load_step(step_file, unify_faces=True)

    assert len(raw_parts) == 1
    assert len(unified_parts) == 1

    # Raw shape has split faces (> 7); unified block with 1 bore has exactly 7 faces
    # (6 outer box faces + 1 unified cylindrical bore face).
    assert len(raw_parts[0].faces) > 7
    assert len(unified_parts[0].faces) == 7

    # Every original face index is accounted for in face_origin_map, and at least
    # one logical face merges multiple original faces.
    merged_counts = [len(v) for v in unified_parts[0].face_origin_map.values()]
    assert any(c >= 2 for c in merged_counts)

    # Unified shape must stay topologically valid and triangulate every face.
    assert BRepCheck_Analyzer(unified_parts[0].shape).IsValid()
    BRepMesh_IncrementalMesh(unified_parts[0].shape, 0.2, False, 0.5, True)
    for face in unified_parts[0].faces:
        tri = BRep_Tool.Triangulation_s(face, TopLoc_Location())
        assert tri is not None and tri.NbTriangles() > 0


def test_flat_multi_solid_compound_splits_into_parts(tmp_path: Path):
    step_file = _write_flat_compound_step(tmp_path / "flat_compound.step")
    loaded = load_assembly(step_file)

    assert len(loaded.parts) == 2
    assert len({p.part_id for p in loaded.parts}) == 2
    assert all(len(p.faces) == 6 for p in loaded.parts)

    centers = sorted(tuple(np.round(_bbox_center(p.shape), 3)) for p in loaded.parts)
    assert centers == [(5.0, 5.0, 5.0), (55.0, 5.0, 5.0)]


def test_deterministic_ids_across_repeated_loads(tmp_path: Path):
    step_file = _write_xcaf_assembly(tmp_path / "determinism.step")
    run1 = load_step(step_file)
    run2 = load_step(step_file)

    assert [p.part_id for p in run1] == [p.part_id for p in run2]
    assert [p.prototype_id for p in run1] == [p.prototype_id for p in run2]
    assert [len(p.faces) for p in run1] == [len(p.faces) for p in run2]
    assert [p.face_origin_map for p in run1] == [p.face_origin_map for p in run2]


def test_missing_file_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_step(tmp_path / "does_not_exist.step")


def test_load_assemblies_combines_multiple_step_files_without_id_collisions(
    tmp_path: Path,
):
    # Use two separate files (even with the same filename in different folders)
    # to confirm file-index namespacing prevents any part_id/prototype_id clash.
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = _write_xcaf_assembly(dir_a / "part.step")
    file_b = _write_flat_compound_step(dir_b / "part.step")

    combined = load_assemblies([file_a, file_b])

    assert combined.source_paths == [file_a, file_b]
    # 3 parts from XCAF assembly + 2 parts from flat compound = 5 total
    assert len(combined.parts) == 5
    # Every part_id is globally unique across both files
    part_ids = [p.part_id for p in combined.parts]
    assert len(set(part_ids)) == 5
    assert any(pid.startswith("file0:part::") for pid in part_ids)
    assert any(pid.startswith("file1:part::") for pid in part_ids)

    # Prototypes from file0 and file1 never collide, while prototype reuse
    # inside file0 (the two cubes) is still preserved.
    file0_parts = [p for p in combined.parts if p.part_id.startswith("file0:")]
    file1_parts = [p for p in combined.parts if p.part_id.startswith("file1:")]
    assert {p.prototype_id for p in file0_parts}.isdisjoint(
        {p.prototype_id for p in file1_parts}
    )
    file0_cubes = [p for p in file0_parts if len(p.faces) == 6]
    assert len(file0_cubes) == 2
    assert file0_cubes[0].prototype_id == file0_cubes[1].prototype_id

    # Combined tree prints both files cleanly
    tree = combined.format_tree()
    assert "file0:part::" in tree
    assert "file1:part::" in tree


def test_load_assemblies_rejects_empty_list():
    with pytest.raises(ValueError, match="at least one STEP file"):
        load_assemblies([])
