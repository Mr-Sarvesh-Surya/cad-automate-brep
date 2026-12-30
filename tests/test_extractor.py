"""Unit tests for Module 2: B-Rep Feature Extractor."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCP.collections import Array1_double, Array1_int, Array2_gp_Pnt
from OCP.Geom import Geom_BSplineSurface
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from cad_automate.features import (
    canonicalize_axis,
    extract_assembly_features,
    extract_part_features,
)
from cad_automate.loading import load_assembly, load_step


# --------------------------------------------------------------------------
# Synthetic STEP fixture helpers (OCP)
# --------------------------------------------------------------------------
def _write_step(shape, path: Path) -> Path:
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(path))
    return path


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


def _make_slotted_block():
    """30x20x20 block with a 10mm-wide, 8mm-deep rectangular through-slot along Y."""
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -10.0, 0.0), 30.0, 20.0, 20.0).Shape()
    cutter = BRepPrimAPI_MakeBox(gp_Pnt(-5.0, -15.0, 12.0), 10.0, 30.0, 15.0).Shape()
    return BRepAlgoAPI_Cut(block, cutter).Shape()


def _write_reused_slot_assembly(path: Path) -> Path:
    """XCAF assembly with 2 rotated/translated instances of the same slotted block."""
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    proto_label = st.AddShape(_make_slotted_block(), False)
    TDataStd_Name.Set_s(proto_label, TCollection_ExtendedString("SlotBlockProto"))

    root = st.NewShape()
    TDataStd_Name.Set_s(root, TCollection_ExtendedString("SlotAsm"))
    c1 = st.AddComponent(root, proto_label, _make_location(0.0, 0.0, 0.0, 0.0))
    TDataStd_Name.Set_s(c1, TCollection_ExtendedString("SlotBlock_A"))
    c2 = st.AddComponent(root, proto_label, _make_location(100.0, 50.0, 10.0, 90.0))
    TDataStd_Name.Set_s(c2, TCollection_ExtendedString("SlotBlock_B"))

    st.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    assert writer.Transfer(doc, STEPControl_AsIs)
    assert writer.Write(str(path))
    return path


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_canonicalize_axis_signs():
    assert canonicalize_axis([0.0, 0.0, -5.0]) == (0.0, 0.0, 1.0)
    assert canonicalize_axis([-3.0, 0.0, 0.0]) == (1.0, 0.0, 0.0)
    assert canonicalize_axis([0.0, -1.0, 1.0]) == pytest.approx(
        (0.0, math.sqrt(0.5), -math.sqrt(0.5))
    )
    assert canonicalize_axis([1e-13, -1e-13, -2.0]) == (0.0, 0.0, 1.0)


def test_box_outward_normals_areas_and_convex_edges(tmp_path: Path):
    box = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 10.0, 20.0, 30.0).Shape()
    step = _write_step(box, tmp_path / "box.step")
    parts = load_step(step)
    assert len(parts) == 1

    descs = extract_part_features(parts[0])
    assert len(descs) == 6
    assert all(d.surface_type == "plane" for d in descs)
    assert all(d.convexity == "flat" for d in descs)

    # Areas of 10x20x30 box: two each of 200, 300, 600
    assert sorted(round(d.area, 3) for d in descs) == [200.0, 200.0, 300.0, 300.0, 600.0, 600.0]

    # Every outward normal points away from the box center (5, 10, 15)
    center = np.array([5.0, 10.0, 15.0])
    for d in descs:
        to_face = np.asarray(d.origin) - center
        assert float(np.dot(d.direction, to_face)) > 0.0
        assert len(d.sample_points) >= 5
        # Every face of a box shares 4 convex outer edges
        assert len(d.adjacent) == 4
        assert all(edge_t == "convex" for edge_t in d.adjacent.values())


def test_peg_convex_vs_bore_concave_and_axis_canonicalization(tmp_path: Path):
    # Peg oriented along -Z so we also verify axis sign canonicalization -> (0, 0, +1)
    ax_neg_z = gp_Ax2(gp_Pnt(0.0, 0.0, 20.0), gp_Dir(0.0, 0.0, -1.0))
    peg = BRepPrimAPI_MakeCylinder(ax_neg_z, 5.0, 20.0).Shape()
    peg_parts = load_step(_write_step(peg, tmp_path / "peg.step"))
    peg_descs = extract_part_features(peg_parts[0])

    cyls = [d for d in peg_descs if d.surface_type == "cylinder"]
    planes = [d for d in peg_descs if d.surface_type == "plane"]
    assert len(cyls) == 1
    assert len(planes) == 2
    assert cyls[0].convexity == "convex"
    assert cyls[0].radius == pytest.approx(5.0, abs=1e-6)
    assert cyls[0].direction == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    # Top and bottom end caps have opposite outward normals (+Z and -Z)
    cap_normals = sorted(round(p.direction[2], 3) for p in planes)
    assert cap_normals == [-1.0, 1.0]

    # Block with through-bore (r = 5.0)
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -15.0, 0.0), 30.0, 30.0, 20.0).Shape()
    cutter = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, -5.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 30.0
    ).Shape()
    bored_block = BRepAlgoAPI_Cut(block, cutter).Shape()
    bore_parts = load_step(_write_step(bored_block, tmp_path / "bore.step"))
    bore_descs = extract_part_features(bore_parts[0])

    bore_cyls = [d for d in bore_descs if d.surface_type == "cylinder"]
    assert len(bore_cyls) == 1
    assert bore_cyls[0].convexity == "concave"
    assert bore_cyls[0].radius == pytest.approx(5.0, abs=1e-6)
    assert bore_cyls[0].direction == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)


def test_slotted_block_concave_and_convex_dihedrals(tmp_path: Path):
    slotted = _make_slotted_block()
    parts = load_step(_write_step(slotted, tmp_path / "slot.step"))
    descs = extract_part_features(parts[0])

    # Identify slot floor: planar face at z = 12 with outward normal +Z
    floor = next(
        d
        for d in descs
        if d.surface_type == "plane"
        and abs(d.origin[2] - 12.0) < 1e-3
        and d.direction[2] > 0.99
    )
    # Identify the two vertical slot walls at x = -5 (normal +X) and x = +5 (normal -X)
    walls = [
        d
        for d in descs
        if d.surface_type == "plane"
        and abs(abs(d.origin[0]) - 5.0) < 1e-3
        and abs(d.direction[0]) > 0.99
    ]
    assert len(walls) == 2

    # Slot wall-to-floor edges MUST be concave
    for wall in walls:
        assert floor.adjacent[wall.face_id] == "concave"
        assert wall.adjacent[floor.face_id] == "concave"

    # Outer bottom face (z = 0, normal -Z) must have only convex edges
    bottom = next(
        d
        for d in descs
        if d.surface_type == "plane"
        and abs(d.origin[2]) < 1e-3
        and d.direction[2] < -0.99
    )
    assert len(bottom.adjacent) == 4
    assert all(et == "convex" for et in bottom.adjacent.values())


def test_cone_sphere_torus_and_concave_sphere_cavity(tmp_path: Path):
    # Cone frustum: R1=10 at z=0, R2=5 at z=10 -> half_angle = atan(5/10), apex at (0,0,20)
    cone = BRepPrimAPI_MakeCone(10.0, 5.0, 10.0).Shape()
    cone_descs = extract_part_features(
        load_step(_write_step(cone, tmp_path / "cone.step"))[0]
    )
    cones = [d for d in cone_descs if d.surface_type == "cone"]
    assert len(cones) == 1
    assert cones[0].convexity == "convex"
    assert cones[0].half_angle_deg == pytest.approx(
        math.degrees(math.atan2(5.0, 10.0)), abs=1e-4
    )
    assert cones[0].origin == pytest.approx((0.0, 0.0, 20.0), abs=1e-4)
    assert cones[0].direction == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    # Outer sphere (convex)
    sph = BRepPrimAPI_MakeSphere(gp_Pnt(1.0, 2.0, 3.0), 7.5).Shape()
    sph_descs = extract_part_features(
        load_step(_write_step(sph, tmp_path / "sphere.step"))[0]
    )
    assert len(sph_descs) == 1
    assert sph_descs[0].surface_type == "sphere"
    assert sph_descs[0].convexity == "convex"
    assert sph_descs[0].radius == pytest.approx(7.5, abs=1e-6)
    assert sph_descs[0].origin == pytest.approx((1.0, 2.0, 3.0), abs=1e-6)

    # Concave spherical dimple cut into a block
    blk = BRepPrimAPI_MakeBox(gp_Pnt(-10.0, -10.0, 0.0), 20.0, 20.0, 20.0).Shape()
    dimple = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, 20.0), 6.0).Shape()
    socket = BRepAlgoAPI_Cut(blk, dimple).Shape()
    sock_descs = extract_part_features(
        load_step(_write_step(socket, tmp_path / "socket.step"))[0]
    )
    sock_sph = [d for d in sock_descs if d.surface_type == "sphere"]
    assert len(sock_sph) == 1
    assert sock_sph[0].convexity == "concave"
    assert sock_sph[0].radius == pytest.approx(6.0, abs=1e-6)

    # Torus: major R=12, minor r=3
    tor = BRepPrimAPI_MakeTorus(12.0, 3.0).Shape()
    tor_descs = extract_part_features(
        load_step(_write_step(tor, tmp_path / "torus.step"))[0]
    )
    assert len(tor_descs) == 1
    assert tor_descs[0].surface_type == "torus"
    assert tor_descs[0].convexity == "convex"
    assert tor_descs[0].radius == pytest.approx(12.0, abs=1e-6)
    assert tor_descs[0].minor_radius == pytest.approx(3.0, abs=1e-6)
    assert tor_descs[0].direction == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)


def test_smooth_fillet_edges(tmp_path: Path):
    box = BRepPrimAPI_MakeBox(20.0, 20.0, 20.0).Shape()
    fillet = BRepFilletAPI_MakeFillet(box)
    exp = TopExp_Explorer(box, TopAbs_EDGE)
    # Fillet one vertical edge along Z
    while exp.More():
        edge = TopoDS.Edge(exp.Current())
        fillet.Add(3.0, edge)
        break
    fillet.Build()
    filleted = fillet.Shape()

    parts = load_step(_write_step(filleted, tmp_path / "fillet.step"))
    descs = extract_part_features(parts[0])

    cyls = [d for d in descs if d.surface_type == "cylinder"]
    assert len(cyls) == 1
    assert cyls[0].convexity == "convex"
    assert cyls[0].radius == pytest.approx(3.0, abs=1e-4)

    # The cylindrical fillet meets its two adjacent side planes tangentially -> "smooth"
    smooth_neighbors = [fid for fid, et in cyls[0].adjacent.items() if et == "smooth"]
    assert len(smooth_neighbors) == 2


def test_freeform_surface_classified_other_with_warning(tmp_path: Path):
    # Build a wavy B-spline face (not plane/cylinder/cone/sphere/torus)
    poles = Array2_gp_Pnt(1, 3, 1, 3)
    for i in range(1, 4):
        for j in range(1, 4):
            z = 2.0 if (i == 2 and j == 2) else 0.0
            poles.SetValue(i, j, gp_Pnt((i - 1) * 10.0, (j - 1) * 10.0, z))

    uknots = Array1_double(1, 2)
    uknots.SetValue(1, 0.0)
    uknots.SetValue(2, 1.0)
    vknots = Array1_double(1, 2)
    vknots.SetValue(1, 0.0)
    vknots.SetValue(2, 1.0)

    umults = Array1_int(1, 2)
    umults.SetValue(1, 3)
    umults.SetValue(2, 3)
    vmults = Array1_int(1, 2)
    vmults.SetValue(1, 3)
    vmults.SetValue(2, 3)

    bsurf = Geom_BSplineSurface(poles, uknots, vknots, umults, vmults, 2, 2)
    face = BRepBuilderAPI_MakeFace(bsurf, 1e-6).Face()

    parts = load_step(_write_step(face, tmp_path / "bspline.step"), unify_faces=False)
    warnings: list[str] = []
    descs = extract_part_features(parts[0], warnings=warnings)

    assert len(descs) == 1
    assert descs[0].surface_type == "other"
    assert descs[0].convexity == "unknown"
    assert len(warnings) == 1
    assert "Skipped freeform" in warnings[0]


def test_prototype_reuse_and_disk_cache(tmp_path: Path):
    step = _write_reused_slot_assembly(tmp_path / "slot_asm.step")
    loaded = load_assembly(step)
    assert len(loaded.parts) == 2
    assert loaded.parts[0].prototype_id == loaded.parts[1].prototype_id

    cache_dir = tmp_path / "cache"
    res1 = extract_assembly_features(
        loaded.parts,
        cache_source_paths=loaded.source_paths,
        cache_dir=cache_dir,
    )
    # Cache file was created
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1

    # Compare prototype-reused descriptors for part 1 against direct extraction
    part1 = loaded.parts[1]
    direct_p1 = extract_part_features(part1)
    reused_p1 = [d for d in res1.descriptors if d.part_id == part1.part_id]
    assert len(reused_p1) == len(direct_p1)

    for r_desc, d_desc in zip(reused_p1, direct_p1):
        assert r_desc.face_id == d_desc.face_id
        assert r_desc.surface_type == d_desc.surface_type
        assert r_desc.convexity == d_desc.convexity
        assert r_desc.adjacent == d_desc.adjacent
        assert r_desc.direction == pytest.approx(d_desc.direction, abs=1e-5)
        assert r_desc.origin == pytest.approx(d_desc.origin, abs=1e-4)
        assert r_desc.bbox_min == pytest.approx(d_desc.bbox_min, abs=1e-4)
        assert r_desc.bbox_max == pytest.approx(d_desc.bbox_max, abs=1e-4)

    # Second call hits disk cache and returns identical descriptors
    res2 = extract_assembly_features(
        loaded.parts,
        cache_source_paths=loaded.source_paths,
        cache_dir=cache_dir,
    )
    assert res2.descriptors == res1.descriptors
    assert res2.warnings == res1.warnings
