"""B-Rep tessellation and edge-polyline extraction for the 3D CAD Inspector.

Uses OpenCASCADE's ``BRepMesh_IncrementalMesh`` to generate per-face triangle
meshes with outward-consistent winding (honoring ``TopAbs_REVERSED``), smooth
area-weighted vertex normals, native XCAF RGB colors, and crisp B-Rep edge
polylines tagged by Module 2 edge dihedral type (convex/concave/smooth).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher,
)
from OCP.GeomAbs import GeomAbs_Line
from OCP.ShapeFix import ShapeFix_Face
from OCP.ShapeUpgrade import ShapeUpgrade_ClosedFaceDivide
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from cad_automate.features.extractor import ExtractionResult
from cad_automate.loading.loader import AssemblyNode, LoadedAssembly
from cad_automate.schemas import FaceDescriptor, PartInstance


def _shape_diagonal(shape) -> float:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return 100.0
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    dx = pmax.X() - pmin.X()
    dy = pmax.Y() - pmin.Y()
    dz = pmax.Z() - pmin.Z()
    return max(1e-3, math.sqrt(dx * dx + dy * dy + dz * dz))


def _compute_smooth_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth per-vertex normals from triangles."""
    n_verts = positions.shape[0]
    normals = np.zeros((n_verts, 3), dtype=np.float64)
    if indices.size == 0:
        return normals
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], face_normals)
    np.add.at(normals, tris[:, 1], face_normals)
    np.add.at(normals, tris[:, 2], face_normals)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    nonzero = lens[:, 0] > 1e-12
    normals[nonzero] /= lens[nonzero]
    normals[~nonzero] = np.array([0.0, 0.0, 1.0])
    return normals


def _extract_edge_segments(
    part: PartInstance,
    descriptors: list[FaceDescriptor],
) -> dict[str, list[float]]:
    """Extract B-Rep edge polylines grouped by dihedral type for LineSegments."""
    buckets: dict[str, list[float]] = {
        "convex": [],
        "concave": [],
        "smooth": [],
        "boundary": [],
    }
    face_index_map = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    for face in part.faces:
        face_index_map.Add(face)

    edge_face_map = (
        IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher()
    )
    TopExp.MapShapesAndAncestors_s(
        part.shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map
    )

    desc_by_id = {d.face_id: d for d in descriptors}

    for e_idx in range(1, edge_face_map.Extent() + 1):
        edge = TopoDS.Edge(edge_face_map.FindKey(e_idx))
        if BRep_Tool.Degenerated_s(edge):
            continue

        incident_ids: list[int] = []
        for f_shape in edge_face_map.FindFromIndex(e_idx):
            f_idx = face_index_map.FindIndex(f_shape)
            if f_idx > 0:
                fid = f_idx - 1
                if fid not in incident_ids:
                    incident_ids.append(fid)

        bucket_name = "boundary"
        if len(incident_ids) == 2:
            id_a, id_b = incident_ids[0], incident_ids[1]
            desc_a = desc_by_id.get(id_a)
            if desc_a is not None and id_b in desc_a.adjacent:
                bucket_name = desc_a.adjacent[id_b]

        curve = BRepAdaptor_Curve(edge)
        t0, t1 = curve.FirstParameter(), curve.LastParameter()
        if not (math.isfinite(t0) and math.isfinite(t1)) or abs(t1 - t0) < 1e-12:
            continue

        n_segs = 1 if curve.GetType() == GeomAbs_Line else 24
        params = np.linspace(t0, t1, n_segs + 1)
        pts = []
        for t in params:
            p = curve.Value(float(t))
            pts.append((round(p.X(), 4), round(p.Y(), 4), round(p.Z(), 4)))

        out = buckets[bucket_name]
        for i in range(len(pts) - 1):
            out.extend(pts[i])
            out.extend(pts[i + 1])

    return buckets


def _extract_face_mesh(
    face,
    desc: FaceDescriptor | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Extract (positions, normals, indices, tri_area) from a meshed TopoDS_Face."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None or tri.NbNodes() == 0 or tri.NbTriangles() == 0:
        return None

    n_nodes = tri.NbNodes()
    n_tris = tri.NbTriangles()
    has_loc = not loc.IsIdentity()
    trsf = loc.Transformation() if has_loc else None

    pos = np.empty((n_nodes, 3), dtype=np.float64)
    for i in range(1, n_nodes + 1):
        p = tri.Node(i)
        if has_loc:
            p = p.Transformed(trsf)
        pos[i - 1] = (p.X(), p.Y(), p.Z())

    is_rev = face.Orientation() == TopAbs_REVERSED
    idx = np.empty(n_tris * 3, dtype=np.int32)
    for t in range(1, n_tris + 1):
        i1, i2, i3 = tri.Triangle(t).Get()
        base = (t - 1) * 3
        if is_rev:
            idx[base] = i1 - 1
            idx[base + 1] = i3 - 1
            idx[base + 2] = i2 - 1
        else:
            idx[base] = i1 - 1
            idx[base + 1] = i2 - 1
            idx[base + 2] = i3 - 1

    if desc is not None and desc.surface_type == "plane":
        nrm = np.tile(np.asarray(desc.direction, dtype=np.float64), (n_nodes, 1))
    else:
        nrm = _compute_smooth_normals(pos, idx)

    tris = idx.reshape(-1, 3)
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    tri_area = float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
    return pos, nrm, idx, tri_area


def _tessellate_split_periodic_face(
    face,
    desc: FaceDescriptor | None,
    lin_defl: float,
    angular_deflection: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Split a closed periodic face for triangulation when seam removal breaks OCCT's mesher."""
    div = ShapeUpgrade_ClosedFaceDivide(face)
    div.SetNbSplitPoints(2)
    div.Perform()
    res = div.Result()
    BRepTools.Clean_s(res)
    BRepMesh_IncrementalMesh(res, lin_defl, False, angular_deflection, True)

    all_pos: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_idx: list[np.ndarray] = []
    vert_offset = 0
    total_area = 0.0

    exp = TopExp_Explorer(res, TopAbs_FACE)
    while exp.More():
        sub_face = TopoDS.Face(exp.Current())
        sub_mesh = _extract_face_mesh(sub_face, desc)
        if sub_mesh is not None:
            p, n, idx, a = sub_mesh
            all_pos.append(p)
            all_nrm.append(n)
            all_idx.append(idx + vert_offset)
            vert_offset += p.shape[0]
            total_area += a
        exp.Next()

    if not all_pos:
        return None
    return (
        np.vstack(all_pos),
        np.vstack(all_nrm),
        np.concatenate(all_idx),
        total_area,
    )


def tessellate_part(
    part: PartInstance,
    descriptors: list[FaceDescriptor],
    *,
    linear_deflection: float | None = None,
    angular_deflection: float = 0.5,
) -> dict[str, Any]:
    """Tessellate one ``PartInstance`` into per-face meshes and edge segments."""
    diag = _shape_diagonal(part.shape)
    lin_defl = (
        linear_deflection
        if linear_deflection is not None
        else max(0.05, min(0.5, diag * 0.0025))
    )
    BRepMesh_IncrementalMesh(part.shape, lin_defl, False, angular_deflection, True)

    desc_by_id = {d.face_id: d for d in descriptors}
    faces_payload: list[dict[str, Any]] = []

    for face_id, face in enumerate(part.faces):
        desc = desc_by_id.get(face_id)
        mesh = _extract_face_mesh(face, desc)
        if mesh is None:
            # Per-face fallback: heal face wire/p-curves and remesh individually
            fixer = ShapeFix_Face(face)
            fixer.Perform()
            fixed_face = fixer.Face()
            BRepMesh_IncrementalMesh(fixed_face, lin_defl, False, angular_deflection, True)
            mesh = _extract_face_mesh(fixed_face, desc)
            if mesh is None:
                continue

        pos, nrm, idx, tri_area = mesh

        # Detect faces where the mesher dropped most of the surface (typically
        # closed periodic faces whose seam was removed by UnifySameDomain).
        # The exact B-Rep area is measured here directly (never from cached
        # descriptors) so this check cannot be fooled by stale data.
        gprops = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, gprops)
        brep_area = abs(float(gprops.Mass()))
        if brep_area > 1.0 and abs(tri_area - brep_area) > 0.25 * brep_area:
            split_mesh = _tessellate_split_periodic_face(
                face, desc, lin_defl, angular_deflection
            )
            if split_mesh is not None and abs(split_mesh[3] - brep_area) < abs(tri_area - brep_area):
                pos, nrm, idx, tri_area = split_mesh

        color = part.face_colors.get(face_id)
        faces_payload.append(
            {
                "face_id": face_id,
                "positions": np.round(pos, 4).ravel().tolist(),
                "normals": np.round(nrm, 4).ravel().tolist(),
                "indices": idx.tolist(),
                "color": list(color) if color is not None else None,
            }
        )

    edges = _extract_edge_segments(part, descriptors)
    return {
        "part_id": part.part_id,
        "part_name": part.part_name,
        "prototype_id": part.prototype_id,
        "faces": faces_payload,
        "edges": edges,
    }


def _serialize_tree_node(node: AssemblyNode) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "name": node.name,
        "node_type": node.node_type,
        "prototype_id": node.prototype_id,
        "part_id": node.part.part_id if node.part is not None else None,
        "face_count": len(node.part.faces) if node.part is not None else 0,
        "children": [_serialize_tree_node(c) for c in node.children],
    }


def tessellate_assembly(
    loaded: LoadedAssembly,
    extraction: ExtractionResult,
    *,
    linear_deflection: float | None = None,
) -> dict[str, Any]:
    """Build the complete JSON payload for the interactive 3D CAD Inspector."""
    descs_by_part: dict[str, list[FaceDescriptor]] = {}
    for d in extraction.descriptors:
        descs_by_part.setdefault(d.part_id, []).append(d)

    parts_mesh: list[dict[str, Any]] = []
    descriptors_json: dict[str, list[dict[str, Any]]] = {}
    for part in loaded.parts:
        p_descs = descs_by_part.get(part.part_id, [])
        descriptors_json[part.part_id] = [d.model_dump() for d in p_descs]
        parts_mesh.append(
            tessellate_part(part, p_descs, linear_deflection=linear_deflection)
        )

    return {
        "source_names": [p.name for p in loaded.source_paths],
        "tree": [_serialize_tree_node(r) for r in loaded.roots],
        "descriptors": descriptors_json,
        "meshes": parts_mesh,
        "warnings": extraction.warnings,
        "stats": {
            "part_count": len(loaded.parts),
            "face_count": len(extraction.descriptors),
        },
    }
