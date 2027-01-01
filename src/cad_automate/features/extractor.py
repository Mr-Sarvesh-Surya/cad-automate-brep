"""Module 2 — B-Rep Feature Extractor (OpenCASCADE).

Converts loaded ``PartInstance`` shapes (from Module 1) into deterministic,
world-frame ``FaceDescriptor`` records for downstream signature building and
geometric matching.

Key OCP geometry operations used here:
* ``BRepAdaptor_Surface(face, True)``: queries the analytical surface behind a
  topological face (plane, cylinder, cone, sphere, torus) in world coordinates.
* ``BRepLProp_SLProps`` + ``TopAbs_REVERSED``: evaluates surface normals and
  flips them when the face's topological orientation is reversed so normals
  always point outward from the solid.
* ``BRepGProp.SurfaceProperties_s`` & ``BRepBndLib.AddOptimal_s``: computes
  exact face area, center of mass, and tight world-frame bounding boxes.
* ``BRepClass_FaceClassifier``: filters deterministic UV-grid points so only
  points lying strictly inside the trimmed face boundary are kept.
* ``TopExp.MapShapesAndAncestors_s`` + ``BRepAdaptor_Curve2d``: walks shared
  edges between adjacent logical faces and evaluates both outward normals at
  the edge midpoint to classify the dihedral angle as convex, concave, or smooth.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher,
)
from OCP.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_ON,
    TopAbs_REVERSED,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Face
from pydantic import BaseModel, ConfigDict

from cad_automate.schemas import (
    Convexity,
    EdgeConvexity,
    FaceDescriptor,
    PartInstance,
    SurfaceType,
    Vec3,
)

# Bump whenever loader/unification or extractor output can change face ids.
_CACHE_VERSION = "v2-shapefix"
_ZERO_SNAP = 1e-12
_SURFACE_TYPE_NAMES = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Sphere: "sphere",
    GeomAbs_Torus: "torus",
}


@dataclass
class ExtractionResult:
    """Output of feature extraction across one or more part instances."""

    descriptors: list[FaceDescriptor]
    warnings: list[str] = field(default_factory=list)


class _CachePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    descriptors: list[FaceDescriptor]
    warnings: list[str]


# --------------------------------------------------------------------------
# Vector & math helpers
# --------------------------------------------------------------------------
def _clean_float(val: float) -> float:
    return 0.0 if abs(val) < _ZERO_SNAP else float(val)


def _to_vec3(arr: np.ndarray) -> Vec3:
    return (_clean_float(arr[0]), _clean_float(arr[1]), _clean_float(arr[2]))


def _pnt_to_np(pnt: gp_Pnt) -> np.ndarray:
    return np.array([pnt.X(), pnt.Y(), pnt.Z()], dtype=float)


def _dir_to_np(d) -> np.ndarray:
    return np.array([d.X(), d.Y(), d.Z()], dtype=float)


def _unit_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < _ZERO_SNAP:
        return np.zeros(3, dtype=float)
    return vec / norm


def canonicalize_axis(vec: Sequence[float] | np.ndarray, tol: float = 1e-9) -> Vec3:
    """Return a unit-length axis with deterministic sign.

    The first component (x, then y, then z) whose magnitude exceeds ``tol`` is
    forced positive so opposite representations of the same unsigned axis
    (e.g. ``(0, 0, -1)`` and ``(0, 0, 1)``) map to the exact same tuple.
    """
    arr = _unit_vec(np.asarray(vec, dtype=float))
    for comp in arr:
        if abs(comp) > tol:
            if comp < 0.0:
                arr = -arr
            break
    return _to_vec3(arr)


# --------------------------------------------------------------------------
# Per-face OCP geometry helpers
# --------------------------------------------------------------------------
def _face_outward_normal_at_uv(
    face: TopoDS_Face,
    surf: BRepAdaptor_Surface,
    u: float,
    v: float,
) -> np.ndarray | None:
    """Evaluate the outward unit normal at ``(u, v)``, honoring ``TopAbs_REVERSED``."""
    props = BRepLProp_SLProps(surf, u, v, 1, 1e-6)
    if not props.IsNormalDefined():
        return None
    normal = _dir_to_np(props.Normal())
    if face.Orientation() == TopAbs_REVERSED:
        normal = -normal
    return _unit_vec(normal)


def _face_area_and_centroid(face: TopoDS_Face) -> tuple[float, np.ndarray]:
    gprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, gprops)
    area = max(0.0, float(gprops.Mass()))
    com = _pnt_to_np(gprops.CentreOfMass())
    return area, com


def _face_tight_bbox(face: TopoDS_Face) -> tuple[Vec3, Vec3]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(face, box, False, False)
    if box.IsVoid():
        BRepBndLib.Add_s(face, box)
    if box.IsVoid():
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    return (
        (_clean_float(pmin.X()), _clean_float(pmin.Y()), _clean_float(pmin.Z())),
        (_clean_float(pmax.X()), _clean_float(pmax.Y()), _clean_float(pmax.Z())),
    )


def _sample_face_interior(
    face: TopoDS_Face,
    surf: BRepAdaptor_Surface,
    grid_n: int = 5,
) -> list[tuple[float, float, Vec3]]:
    """Sample deterministic interior points on a trimmed face via UV grid.

    Returns a list of ``(u, v, (x, y, z))`` tuples guaranteed to lie inside
    the face's trim boundary (falling back to a finer 9x9 grid, then boundary
    points if the face is very narrow or perforated).
    """
    u1, u2 = surf.FirstUParameter(), surf.LastUParameter()
    v1, v2 = surf.FirstVParameter(), surf.LastVParameter()
    if not all(math.isfinite(x) for x in (u1, u2, v1, v2)):
        return []

    def _probe(n: int, accept_on: bool = False) -> list[tuple[float, float, Vec3]]:
        us = np.linspace(u1, u2, n + 2)[1:-1]
        vs = np.linspace(v1, v2, n + 2)[1:-1]
        hits: list[tuple[float, float, Vec3]] = []
        for u in us:
            for v in vs:
                clf = BRepClass_FaceClassifier(face, gp_Pnt2d(float(u), float(v)), 1e-6)
                state = clf.State()
                if state == TopAbs_IN or (accept_on and state == TopAbs_ON):
                    pt = _pnt_to_np(surf.Value(float(u), float(v)))
                    hits.append((float(u), float(v), _to_vec3(pt)))
        return hits

    samples = _probe(grid_n, accept_on=False)
    if len(samples) < 5:
        finer = _probe(9, accept_on=False)
        if len(finer) > len(samples):
            samples = finer
    if not samples:
        samples = _probe(5, accept_on=True)
    if not samples:
        u_mid = 0.5 * (u1 + u2)
        v_mid = 0.5 * (v1 + v2)
        pt = _pnt_to_np(surf.Value(u_mid, v_mid))
        samples = [(u_mid, v_mid, _to_vec3(pt))]
    return samples


def _classify_face_convexity(
    surface_type: SurfaceType,
    face: TopoDS_Face,
    surf: BRepAdaptor_Surface,
    samples: list[tuple[float, float, Vec3]],
    origin: np.ndarray,
    direction: np.ndarray,
    radius: float | None,
) -> Convexity:
    """Classify face curvature convexity relative to the solid interior."""
    if surface_type == "plane":
        return "flat"
    if surface_type == "other" or not samples:
        return "unknown"

    # Use a central sample point where the surface normal is well-defined.
    u, v, pt_tuple = samples[len(samples) // 2]
    outward = _face_outward_normal_at_uv(face, surf, u, v)
    if outward is None:
        for cand_u, cand_v, cand_pt in samples:
            outward = _face_outward_normal_at_uv(face, surf, cand_u, cand_v)
            if outward is not None:
                pt_tuple = cand_pt
                break
    if outward is None:
        return "unknown"

    pt = np.asarray(pt_tuple, dtype=float)
    rel = pt - origin

    if surface_type in ("cylinder", "cone"):
        radial = rel - float(np.dot(rel, direction)) * direction
    elif surface_type == "sphere":
        radial = rel
    elif surface_type == "torus" and radius is not None:
        # Project onto torus equatorial plane to locate the local tube center.
        in_plane = rel - float(np.dot(rel, direction)) * direction
        in_plane_norm = float(np.linalg.norm(in_plane))
        if in_plane_norm < _ZERO_SNAP:
            return "unknown"
        tube_center = origin + radius * (in_plane / in_plane_norm)
        radial = pt - tube_center
    else:
        return "unknown"

    if float(np.linalg.norm(radial)) < _ZERO_SNAP:
        return "unknown"

    dot_val = float(np.dot(outward, radial))
    if dot_val > 0.0:
        return "convex"
    if dot_val < 0.0:
        return "concave"
    return "unknown"


# --------------------------------------------------------------------------
# Edge dihedral convexity
# --------------------------------------------------------------------------
def _find_edge_orientation_in_face(face: TopoDS_Face, edge) -> bool:
    """Return True if ``edge`` appears REVERSED inside ``face``'s wire."""
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        e_in_face = TopoDS.Edge(exp.Current())
        if e_in_face.IsSame(edge):
            return e_in_face.Orientation() == TopAbs_REVERSED
        exp.Next()
    return False


def _normal_on_face_at_edge_param(
    face: TopoDS_Face,
    surf: BRepAdaptor_Surface,
    edge,
    t_mid: float,
) -> np.ndarray | None:
    """Evaluate the face's outward normal at parameter ``t_mid`` along ``edge``."""
    try:
        c2d = BRepAdaptor_Curve2d(edge, face)
        uv = c2d.Value(t_mid)
        return _face_outward_normal_at_uv(face, surf, uv.X(), uv.Y())
    except Exception:
        return None


def _compute_edge_dihedrals(
    part: PartInstance,
    surfs: list[BRepAdaptor_Surface],
    *,
    smooth_tol_deg: float = 1.0,
) -> dict[int, dict[int, EdgeConvexity]]:
    """Classify every shared edge between distinct logical faces of a part.

    For two faces ``F_a``, ``F_b`` meeting along an edge ``E`` with tangent
    ``T_a`` oriented so ``F_a`` lies to the left when viewed from its outward
    normal ``N_a``:
    * If ``angle(N_a, N_b) <= smooth_tol_deg`` -> ``"smooth"``.
    * Else ``(N_a x N_b) . T_a > 0`` -> ``"convex"`` (outer edge).
    * Else ``(N_a x N_b) . T_a < 0`` -> ``"concave"`` (inner/slot edge).
    """
    n_faces = len(part.faces)
    adjacency: dict[int, dict[int, EdgeConvexity]] = {i: {} for i in range(n_faces)}
    if n_faces < 2:
        return adjacency

    # Map each TopoDS_Face (by OCCT IsSame identity) -> logical face_id.
    face_index_map = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    for face in part.faces:
        face_index_map.Add(face)

    edge_face_map = (
        IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher()
    )
    TopExp.MapShapesAndAncestors_s(
        part.shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map
    )

    smooth_tol_rad = math.radians(smooth_tol_deg)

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

        # Only manifold shared edges between exactly two distinct faces.
        if len(incident_ids) != 2:
            continue

        id_a, id_b = incident_ids[0], incident_ids[1]
        face_a, face_b = part.faces[id_a], part.faces[id_b]

        curve = BRepAdaptor_Curve(edge)
        t_first, t_last = curve.FirstParameter(), curve.LastParameter()
        if not (math.isfinite(t_first) and math.isfinite(t_last)):
            continue
        t_mid = 0.5 * (t_first + t_last)

        pnt = gp_Pnt()
        tan_vec = gp_Vec()
        curve.D1(t_mid, pnt, tan_vec)
        tangent = _unit_vec(np.array([tan_vec.X(), tan_vec.Y(), tan_vec.Z()], dtype=float))
        if float(np.linalg.norm(tangent)) < _ZERO_SNAP:
            continue

        if _find_edge_orientation_in_face(face_a, edge):
            tangent = -tangent

        n_a = _normal_on_face_at_edge_param(face_a, surfs[id_a], edge, t_mid)
        n_b = _normal_on_face_at_edge_param(face_b, surfs[id_b], edge, t_mid)
        if n_a is None or n_b is None:
            continue

        cos_theta = float(np.clip(np.dot(n_a, n_b), -1.0, 1.0))
        theta = math.acos(cos_theta)

        if theta <= smooth_tol_rad:
            edge_type: EdgeConvexity = "smooth"
        else:
            cross = np.cross(n_a, n_b)
            sign = float(np.dot(cross, tangent))
            edge_type = "convex" if sign >= 0.0 else "concave"

        # If two faces share multiple edges, prefer non-smooth over smooth.
        prev = adjacency[id_a].get(id_b)
        if prev is None or (prev == "smooth" and edge_type != "smooth"):
            adjacency[id_a][id_b] = edge_type
            adjacency[id_b][id_a] = edge_type

    return adjacency


# --------------------------------------------------------------------------
# Single-part & assembly extraction
# --------------------------------------------------------------------------
def extract_part_features(
    part: PartInstance,
    *,
    smooth_tol_deg: float = 1.0,
    warnings: list[str] | None = None,
) -> list[FaceDescriptor]:
    """Extract world-frame ``FaceDescriptor`` objects for all logical faces of a part."""
    surfs = [BRepAdaptor_Surface(face, True) for face in part.faces]
    adjacency = _compute_edge_dihedrals(part, surfs, smooth_tol_deg=smooth_tol_deg)

    descriptors: list[FaceDescriptor] = []
    for face_id, (face, surf) in enumerate(zip(part.faces, surfs)):
        raw_type = surf.GetType()
        surface_type: SurfaceType = _SURFACE_TYPE_NAMES.get(raw_type, "other")

        area, com = _face_area_and_centroid(face)
        bbox_min, bbox_max = _face_tight_bbox(face)
        samples = _sample_face_interior(face, surf)
        sample_points = [pt for _, _, pt in samples]

        radius: float | None = None
        minor_radius: float | None = None
        half_angle_deg: float | None = None

        if surface_type == "plane":
            pln = surf.Plane()
            normal = _dir_to_np(pln.Axis().Direction())
            if face.Orientation() == TopAbs_REVERSED:
                normal = -normal
            normal = _unit_vec(normal)
            pln_loc = _pnt_to_np(pln.Location())
            # Project face centroid onto the plane so origin sits on the patch.
            origin_np = com - float(np.dot(com - pln_loc, normal)) * normal
            direction_np = normal
            direction_out = _to_vec3(direction_np)

        elif surface_type == "cylinder":
            cyl = surf.Cylinder()
            axis_np = np.asarray(
                canonicalize_axis(_dir_to_np(cyl.Axis().Direction())), dtype=float
            )
            cyl_loc = _pnt_to_np(cyl.Axis().Location())
            origin_np = cyl_loc + float(np.dot(com - cyl_loc, axis_np)) * axis_np
            direction_np = axis_np
            direction_out = _to_vec3(axis_np)
            radius = float(cyl.Radius())

        elif surface_type == "cone":
            cone = surf.Cone()
            axis_np = np.asarray(
                canonicalize_axis(_dir_to_np(cone.Axis().Direction())), dtype=float
            )
            origin_np = _pnt_to_np(cone.Apex())
            direction_np = axis_np
            direction_out = _to_vec3(axis_np)
            half_angle_deg = abs(math.degrees(float(cone.SemiAngle())))

        elif surface_type == "sphere":
            sph = surf.Sphere()
            origin_np = _pnt_to_np(sph.Location())
            direction_np = np.zeros(3, dtype=float)
            direction_out = (0.0, 0.0, 0.0)
            radius = float(sph.Radius())

        elif surface_type == "torus":
            tor = surf.Torus()
            axis_np = np.asarray(
                canonicalize_axis(_dir_to_np(tor.Axis().Direction())), dtype=float
            )
            origin_np = _pnt_to_np(tor.Location())
            direction_np = axis_np
            direction_out = _to_vec3(axis_np)
            radius = float(tor.MajorRadius())
            minor_radius = float(tor.MinorRadius())

        else:
            origin_np = com
            direction_np = np.zeros(3, dtype=float)
            direction_out = (0.0, 0.0, 0.0)
            if warnings is not None:
                warnings.append(
                    f"Skipped freeform/unsupported surface ({raw_type}) on "
                    f"part '{part.part_name}' ({part.part_id}) face {face_id}"
                )

        convexity = _classify_face_convexity(
            surface_type=surface_type,
            face=face,
            surf=surf,
            samples=samples,
            origin=origin_np,
            direction=direction_np,
            radius=radius,
        )

        descriptors.append(
            FaceDescriptor(
                part_id=part.part_id,
                part_name=part.part_name,
                face_id=face_id,
                surface_type=surface_type,
                direction=direction_out,
                origin=_to_vec3(origin_np),
                radius=radius,
                minor_radius=minor_radius,
                half_angle_deg=half_angle_deg,
                area=area,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                convexity=convexity,
                adjacent=dict(sorted(adjacency[face_id].items())),
                sample_points=sample_points,
            )
        )

    return descriptors


def _transform_descriptors_to_instance(
    proto_descriptors: list[FaceDescriptor],
    proto_loc_4x4: np.ndarray,
    target_part: PartInstance,
) -> list[FaceDescriptor] | None:
    """Rigidly transform cached prototype descriptors to another instance.

    Returns ``None`` if the relative transform is not a proper rigid motion
    (e.g., mirrored/scaled instance), signaling the caller to extract directly.
    """
    r_proto = proto_loc_4x4[:3, :3]
    t_proto = proto_loc_4x4[:3, 3]
    r_target = target_part.location_4x4[:3, :3]
    t_target = target_part.location_4x4[:3, 3]

    # Guard against reflection or non-uniform scaling.
    if (
        abs(float(np.linalg.det(r_proto)) - 1.0) > 1e-4
        or abs(float(np.linalg.det(r_target)) - 1.0) > 1e-4
    ):
        return None

    r_rel = r_target @ r_proto.T
    t_rel = t_target - r_rel @ t_proto

    out: list[FaceDescriptor] = []
    for desc, face in zip(proto_descriptors, target_part.faces):
        origin_new = r_rel @ np.asarray(desc.origin, dtype=float) + t_rel

        if desc.surface_type == "plane":
            dir_new = _to_vec3(_unit_vec(r_rel @ np.asarray(desc.direction, dtype=float)))
        elif desc.surface_type in ("cylinder", "cone", "torus"):
            dir_new = canonicalize_axis(r_rel @ np.asarray(desc.direction, dtype=float))
        else:
            dir_new = desc.direction

        pts_new = [
            _to_vec3(r_rel @ np.asarray(pt, dtype=float) + t_rel)
            for pt in desc.sample_points
        ]
        bbox_min, bbox_max = _face_tight_bbox(face)

        out.append(
            FaceDescriptor(
                part_id=target_part.part_id,
                part_name=target_part.part_name,
                face_id=desc.face_id,
                surface_type=desc.surface_type,
                direction=dir_new,
                origin=_to_vec3(origin_new),
                radius=desc.radius,
                minor_radius=desc.minor_radius,
                half_angle_deg=desc.half_angle_deg,
                area=desc.area,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                convexity=desc.convexity,
                adjacent=dict(desc.adjacent),
                sample_points=pts_new,
            )
        )
    return out


# --------------------------------------------------------------------------
# Disk caching & assembly-level entry point
# --------------------------------------------------------------------------
def _compute_cache_key(
    source_paths: Sequence[Path],
    *,
    smooth_tol_deg: float,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"extractor:{_CACHE_VERSION}:smooth={smooth_tol_deg:.6f}\n".encode())
    for p in source_paths:
        resolved = Path(p)
        hasher.update(resolved.name.encode("utf-8"))
        hasher.update(b"\0")
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
    return hasher.hexdigest()


def extract_assembly_features(
    parts: Sequence[PartInstance],
    *,
    smooth_tol_deg: float = 1.0,
    cache_source_paths: Sequence[str | Path] | None = None,
    cache_dir: str | Path | None = None,
) -> ExtractionResult:
    """Extract world-frame features for all parts in an assembly.

    Reuses prototype feature extraction when multiple instances share a
    ``prototype_id``. When both ``cache_source_paths`` and ``cache_dir`` are
    provided, results are cached as ``<cache_dir>/<sha256>.json``.
    """
    cache_file: Path | None = None
    if cache_source_paths and cache_dir is not None:
        paths = [Path(p) for p in cache_source_paths]
        if all(p.is_file() for p in paths):
            key = _compute_cache_key(paths, smooth_tol_deg=smooth_tol_deg)
            cache_file = Path(cache_dir) / f"{key}.json"
            if cache_file.is_file():
                payload = _CachePayload.model_validate_json(
                    cache_file.read_text(encoding="utf-8")
                )
                # Only trust the cache if it matches the loaded topology exactly.
                counts: dict[str, int] = {}
                for d in payload.descriptors:
                    counts[d.part_id] = counts.get(d.part_id, 0) + 1
                expected = {p.part_id: len(p.faces) for p in parts}
                if payload.version == _CACHE_VERSION and counts == {
                    k: v for k, v in expected.items() if v > 0
                }:
                    return ExtractionResult(
                        descriptors=payload.descriptors,
                        warnings=payload.warnings,
                    )

    all_descriptors: list[FaceDescriptor] = []
    warnings: list[str] = []
    proto_cache: dict[str, tuple[list[FaceDescriptor], np.ndarray]] = {}

    for part in parts:
        cached = proto_cache.get(part.prototype_id)
        if cached is not None and len(cached[0]) == len(part.faces):
            proto_descs, proto_loc = cached
            transformed = _transform_descriptors_to_instance(
                proto_descs, proto_loc, part
            )
            if transformed is not None:
                all_descriptors.extend(transformed)
                continue

        part_descs = extract_part_features(
            part, smooth_tol_deg=smooth_tol_deg, warnings=warnings
        )
        proto_cache[part.prototype_id] = (part_descs, part.location_4x4.copy())
        all_descriptors.extend(part_descs)

    result = ExtractionResult(descriptors=all_descriptors, warnings=warnings)

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        payload = _CachePayload(
            version=_CACHE_VERSION,
            descriptors=result.descriptors,
            warnings=result.warnings,
        )
        cache_file.write_text(payload.model_dump_json(indent=2), encoding="utf-8")

    return result
