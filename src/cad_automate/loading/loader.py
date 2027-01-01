"""Module 1 — STEP Loader & Assembly Tree Walker (OpenCASCADE / XCAF).

Reads single-part and multi-level assembly STEP files while preserving the full
CAD assembly tree, part names, world transforms, and prototype sharing.

Key OCP geometry operations used here:
* ``STEPCAFControl_Reader`` + ``TDocStd_Document`` (XCAF): unlike a plain STEP
  reader that flattens everything into one compound, XCAF keeps the assembly
  hierarchy (parent assemblies, sub-assemblies, shared part prototypes, and
  per-instance rigid transforms).
* ``ShapeUpgrade_UnifySameDomain``: stitches adjacent faces that lie on the
  same mathematical surface (e.g. two 180-degree half-cylinders forming one
  bore, or coplanar split faces) into a single logical face.
* ``TopExp.MapShapes_s``: collects all sub-shapes of a given type into an
  ordered indexed map so every logical face gets a deterministic integer ID.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher,
    Sequence_TDF_Label,
)
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.Quantity import Quantity_Color
from OCP.ShapeFix import ShapeFix_Shape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import (
    XCAFDoc_ColorGen,
    XCAFDoc_ColorSurf,
    XCAFDoc_ColorTool,
    XCAFDoc_DocumentTool,
    XCAFDoc_ShapeTool,
)

from cad_automate.schemas import PartInstance, Vec3


# --------------------------------------------------------------------------
# Assembly tree schemas (kernel-side, never serialized directly)
# --------------------------------------------------------------------------
@dataclass
class AssemblyNode:
    """One node in the CAD assembly tree (an assembly/sub-assembly or a part)."""

    node_id: str  # unique label path, e.g. "0:1:1:1/0:1:1:2"
    name: str
    node_type: Literal["assembly", "part"]
    location_4x4: np.ndarray  # world transform of this node
    prototype_id: str | None = None
    children: list[AssemblyNode] = field(default_factory=list)
    part: PartInstance | None = None

    def __post_init__(self) -> None:
        self.location_4x4 = np.asarray(self.location_4x4, dtype=float)
        if self.location_4x4.shape != (4, 4):
            raise ValueError("location_4x4 must be a 4x4 matrix")


@dataclass
class LoadedAssembly:
    """Complete result of loading one or more STEP files: tree + leaf parts."""

    source_path: Path
    roots: list[AssemblyNode]
    parts: list[PartInstance]
    source_paths: list[Path] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.source_paths:
            self.source_paths = [self.source_path]

    def format_tree(self) -> str:
        """Render the assembly tree as an indented text diagram."""
        lines: list[str] = []

        def _walk(node: AssemblyNode, prefix: str, is_last: bool) -> None:
            connector = "`-- " if is_last else "|-- "
            if node.node_type == "part" and node.part is not None:
                n_faces = len(node.part.faces)
                label = (
                    f"[PART] {node.name} "
                    f"(id={node.node_id}, proto={node.prototype_id}, faces={n_faces})"
                )
            else:
                label = f"[ASM]  {node.name} (id={node.node_id})"
            lines.append(f"{prefix}{connector}{label}")
            child_prefix = prefix + ("    " if is_last else "|   ")
            for idx, child in enumerate(node.children):
                _walk(child, child_prefix, idx == len(node.children) - 1)

        for idx, root in enumerate(self.roots):
            _walk(root, "", idx == len(self.roots) - 1)
        return "\n".join(lines)


@dataclass
class _ProcessedPrototype:
    """Cached local-frame prototype after optional face unification."""

    unified_shape: TopoDS_Shape
    faces: list[TopoDS_Face]
    face_origin_map: dict[int, list[int]]
    face_colors: dict[int, Vec3] = field(default_factory=dict)
    default_color: Vec3 | None = None


def _get_xcaf_color(
    color_tool: XCAFDoc_ColorTool | None,
    target: TopoDS_Shape | TDF_Label | None,
) -> Vec3 | None:
    """Query XCAF surface/generic RGB color for a shape or label."""
    if color_tool is None or target is None:
        return None
    qcol = Quantity_Color()
    is_label = isinstance(target, TDF_Label)
    for col_type in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
        found = (
            XCAFDoc_ColorTool.GetColor_s(target, col_type, qcol)
            if is_label
            else color_tool.GetColor(target, col_type, qcol)
        )
        if found:
            return (
                round(float(qcol.Red()), 4),
                round(float(qcol.Green()), 4),
                round(float(qcol.Blue()), 4),
            )
    return None


# --------------------------------------------------------------------------
# Internal OCP helpers
# --------------------------------------------------------------------------
def _label_entry(label: TDF_Label) -> str:
    """Return the stable XCAF label address string (e.g. '0:1:1:2')."""
    entry = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, entry)
    return entry.ToCString()


def _label_name(label: TDF_Label) -> str:
    """Read the TDataStd_Name attribute from an XCAF label, or '' if absent.

    OpenCASCADE auto-populates unnamed reference labels with placeholder strings
    like ``'=>[0:1:1:3]'``; treat those as empty so callers fall back to the
    referred prototype's human-readable name.
    """
    name_attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), name_attr):
        raw = name_attr.Get().ToExtString().strip()
        if raw and not raw.startswith("=>["):
            return raw
    return ""


def _location_to_matrix(loc: TopLoc_Location) -> np.ndarray:
    """Convert an OpenCASCADE TopLoc_Location into a 4x4 homogeneous matrix."""
    mat = np.eye(4, dtype=float)
    if loc.IsIdentity():
        return mat
    trsf = loc.Transformation()
    for r in range(3):
        for c in range(4):
            mat[r, c] = trsf.Value(r + 1, c + 1)
    return mat


def _map_faces(shape: TopoDS_Shape) -> IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher:
    """Collect all faces of a shape in deterministic topological order."""
    face_map = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    return face_map


def _extract_solids(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    """Collect all distinct solids inside a compound shape."""
    solid_map = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, TopAbs_SOLID, solid_map)
    return [solid_map.FindKey(i) for i in range(1, solid_map.Extent() + 1)]


def _process_prototype(
    raw_shape: TopoDS_Shape,
    *,
    unify_faces: bool,
    color_tool: XCAFDoc_ColorTool | None = None,
    proto_label: TDF_Label | None = None,
) -> _ProcessedPrototype:
    """Unify split co-domain faces on a local-frame prototype and index faces.

    Running this once per prototype guarantees that every instance of the same
    part shares identical logical face IDs.
    """
    # Strip any residual top-level location so the prototype lives at identity.
    local_shape = raw_shape.Located(TopLoc_Location())

    orig_map = _map_faces(local_shape)
    n_orig = orig_map.Extent()

    # Extract native XCAF colors from the original faces and prototype before
    # unification alters TopoDS_Face identities.
    default_color = (
        _get_xcaf_color(color_tool, raw_shape)
        or _get_xcaf_color(color_tool, proto_label)
    )
    orig_face_colors: dict[int, Vec3] = {}
    if color_tool is not None:
        raw_orig_map = _map_faces(raw_shape)
        for idx in range(min(n_orig, raw_orig_map.Extent())):
            col = _get_xcaf_color(color_tool, raw_orig_map.FindKey(idx + 1))
            if col is not None:
                orig_face_colors[idx] = col

    if not unify_faces or n_orig == 0:
        faces = [TopoDS.Face(orig_map.FindKey(i)) for i in range(1, n_orig + 1)]
        origin_map = {i: [i] for i in range(n_orig)}
        return _ProcessedPrototype(
            unified_shape=local_shape,
            faces=faces,
            face_origin_map=origin_map,
            face_colors=orig_face_colors,
            default_color=default_color,
        )

    # Stitch adjacent faces lying on the same analytical surface (planes,
    # cylinders, etc.) and merge redundant edges between them.
    unifier = ShapeUpgrade_UnifySameDomain(local_shape, True, True, False)
    unifier.Build()
    unified_shape = unifier.Shape()
    history = unifier.History()

    # Unification can occasionally break periodic/seam p-curves or wire
    # orientations on complex imported solids (causing missing triangulations).
    # Validate topology and heal with ShapeFix_Shape when needed.
    fix_ctx = None
    if not BRepCheck_Analyzer(unified_shape).IsValid():
        fixer = ShapeFix_Shape(unified_shape)
        fixer.Perform()
        repaired = fixer.Shape()
        if BRepCheck_Analyzer(repaired).IsValid():
            unified_shape = repaired
            fix_ctx = fixer.Context()
        elif BRepCheck_Analyzer(local_shape).IsValid():
            # Fallback: never return a broken shape if the raw shape was valid.
            faces = [TopoDS.Face(orig_map.FindKey(i)) for i in range(1, n_orig + 1)]
            origin_map = {i: [i] for i in range(n_orig)}
            return _ProcessedPrototype(
                unified_shape=local_shape,
                faces=faces,
                face_origin_map=origin_map,
                face_colors=orig_face_colors,
                default_color=default_color,
            )

    unified_map = _map_faces(unified_shape)
    n_unified = unified_map.Extent()
    faces = [TopoDS.Face(unified_map.FindKey(i)) for i in range(1, n_unified + 1)]

    def _resolve_unified_idx(candidate: TopoDS_Shape) -> int:
        if fix_ctx is not None:
            candidate = fix_ctx.Apply(candidate)
        return unified_map.FindIndex(candidate)

    origin_map: dict[int, list[int]] = {i: [] for i in range(n_unified)}
    for orig_idx in range(n_orig):
        orig_face = orig_map.FindKey(orig_idx + 1)
        modified = history.Modified(orig_face)
        if modified.Extent() > 0:
            for mod_shape in modified:
                u_idx = _resolve_unified_idx(mod_shape)
                if u_idx > 0:
                    origin_map[u_idx - 1].append(orig_idx)
        elif not history.IsRemoved(orig_face):
            u_idx = _resolve_unified_idx(orig_face)
            if u_idx > 0:
                origin_map[u_idx - 1].append(orig_idx)

    logical_colors: dict[int, Vec3] = {}
    for u_idx, orig_indices in origin_map.items():
        for o_idx in orig_indices:
            if o_idx in orig_face_colors:
                logical_colors[u_idx] = orig_face_colors[o_idx]
                break

    return _ProcessedPrototype(
        unified_shape=unified_shape,
        faces=faces,
        face_origin_map=origin_map,
        face_colors=logical_colors,
        default_color=default_color,
    )


def _instantiate_part(
    part_id: str,
    part_name: str,
    prototype_id: str,
    proto: _ProcessedPrototype,
    world_loc: TopLoc_Location,
    *,
    instance_color: Vec3 | None = None,
) -> PartInstance:
    """Place a cached prototype into the assembly world frame."""
    placed_shape = proto.unified_shape.Moved(world_loc)
    placed_faces = [TopoDS.Face(f.Moved(world_loc)) for f in proto.faces]
    fallback = instance_color or proto.default_color
    face_colors: dict[int, Vec3] = {}
    for fid in range(len(placed_faces)):
        col = proto.face_colors.get(fid) or fallback
        if col is not None:
            face_colors[fid] = col
    return PartInstance(
        part_id=part_id,
        part_name=part_name,
        prototype_id=prototype_id,
        location_4x4=_location_to_matrix(world_loc),
        shape=placed_shape,
        faces=placed_faces,
        face_origin_map={k: list(v) for k, v in proto.face_origin_map.items()},
        face_colors=face_colors,
    )


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def load_assembly(
    step_path: str | Path,
    *,
    unify_faces: bool = True,
) -> LoadedAssembly:
    """Load a STEP file into a full CAD assembly tree and flat part list.

    Parameters
    ----------
    step_path:
        Path to a ``.step`` or ``.stp`` file (single part or assembly).
    unify_faces:
        When ``True`` (default), merge split faces on the same surface into
        logical faces via ``ShapeUpgrade_UnifySameDomain``.
    """
    path = Path(step_path)
    if not path.is_file():
        raise FileNotFoundError(f"STEP file not found: {path}")

    # Force OpenCASCADE to convert STEP length units to millimeters on read.
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)

    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    reader.SetLayerMode(True)

    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise ValueError(f"Failed to read STEP file '{path}' (status={status})")

    if not reader.Transfer(doc):
        raise ValueError(f"Failed to transfer STEP document '{path}' into XCAF")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    free_labels = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(free_labels)

    proto_cache: dict[str, _ProcessedPrototype] = {}
    parts: list[PartInstance] = []

    def _walk_label(
        label: TDF_Label,
        parent_loc: TopLoc_Location,
        parent_path: str,
    ) -> AssemblyNode:
        entry = _label_entry(label)
        node_id = f"{parent_path}/{entry}" if parent_path else entry

        local_loc = XCAFDoc_ShapeTool.GetLocation_s(label)
        world_loc = parent_loc.Multiplied(local_loc)

        # Follow XCAF references so instances inherit geometry/children from
        # their prototype while keeping their own instance path and transform.
        target_label = TDF_Label()
        if XCAFDoc_ShapeTool.IsReference_s(label) and XCAFDoc_ShapeTool.GetReferredShape_s(
            label, target_label
        ):
            name = _label_name(label) or _label_name(target_label) or entry
        else:
            target_label = label
            name = _label_name(label) or entry

        # Branch 1: Explicit XCAF assembly node.
        if XCAFDoc_ShapeTool.IsAssembly_s(target_label):
            comp_seq = Sequence_TDF_Label()
            XCAFDoc_ShapeTool.GetComponents_s(target_label, comp_seq, False)
            children = [
                _walk_label(comp_seq.Value(i), world_loc, node_id)
                for i in range(1, comp_seq.Length() + 1)
            ]
            return AssemblyNode(
                node_id=node_id,
                name=name,
                node_type="assembly",
                location_4x4=_location_to_matrix(world_loc),
                children=children,
            )

        # Branch 2: Leaf shape (single solid/shell, or flat multi-solid compound).
        proto_entry = _label_entry(target_label)
        raw_shape = XCAFDoc_ShapeTool.GetShape_s(target_label)
        inst_color = _get_xcaf_color(color_tool, label)

        if raw_shape.ShapeType() == TopAbs_COMPOUND:
            solids = _extract_solids(raw_shape)
            if len(solids) > 1:
                # Flat STEP compound without assembly structure: split into
                # one part per solid so downstream stages treat each solid
                # independently.
                solid_children: list[AssemblyNode] = []
                for idx, solid in enumerate(solids):
                    solid_proto_id = f"{proto_entry}#solid_{idx}"
                    solid_node_id = f"{node_id}#solid_{idx}"
                    solid_name = f"{name}_solid_{idx}"
                    if solid_proto_id not in proto_cache:
                        proto_cache[solid_proto_id] = _process_prototype(
                            solid,
                            unify_faces=unify_faces,
                            color_tool=color_tool,
                            proto_label=target_label,
                        )
                    # Preserve any local placement carried by the solid itself.
                    solid_world_loc = world_loc.Multiplied(solid.Location())
                    part = _instantiate_part(
                        part_id=solid_node_id,
                        part_name=solid_name,
                        prototype_id=solid_proto_id,
                        proto=proto_cache[solid_proto_id],
                        world_loc=solid_world_loc,
                        instance_color=inst_color,
                    )
                    parts.append(part)
                    solid_children.append(
                        AssemblyNode(
                            node_id=solid_node_id,
                            name=solid_name,
                            node_type="part",
                            prototype_id=solid_proto_id,
                            location_4x4=part.location_4x4,
                            part=part,
                        )
                    )
                return AssemblyNode(
                    node_id=node_id,
                    name=name,
                    node_type="assembly",
                    location_4x4=_location_to_matrix(world_loc),
                    children=solid_children,
                )

        if proto_entry not in proto_cache:
            proto_cache[proto_entry] = _process_prototype(
                raw_shape,
                unify_faces=unify_faces,
                color_tool=color_tool,
                proto_label=target_label,
            )

        part = _instantiate_part(
            part_id=node_id,
            part_name=name,
            prototype_id=proto_entry,
            proto=proto_cache[proto_entry],
            world_loc=world_loc,
            instance_color=inst_color,
        )
        parts.append(part)
        return AssemblyNode(
            node_id=node_id,
            name=name,
            node_type="part",
            prototype_id=proto_entry,
            location_4x4=part.location_4x4,
            part=part,
        )

    identity = TopLoc_Location()
    roots = [
        _walk_label(free_labels.Value(i), identity, "")
        for i in range(1, free_labels.Length() + 1)
    ]

    return LoadedAssembly(source_path=path, roots=roots, parts=parts)


def _namespace_assembly(loaded: LoadedAssembly, prefix: str) -> None:
    """Prefix every node, part, and prototype ID in-place with a file namespace."""
    seen_parts: set[int] = set()

    def _walk(node: AssemblyNode) -> None:
        node.node_id = f"{prefix}::{node.node_id}"
        if node.prototype_id is not None:
            node.prototype_id = f"{prefix}::{node.prototype_id}"
        if node.part is not None and id(node.part) not in seen_parts:
            seen_parts.add(id(node.part))
            node.part.part_id = f"{prefix}::{node.part.part_id}"
            node.part.prototype_id = f"{prefix}::{node.part.prototype_id}"
        for child in node.children:
            _walk(child)

    for root in loaded.roots:
        _walk(root)


def load_assemblies(
    step_paths: Sequence[str | Path],
    *,
    unify_faces: bool = True,
) -> LoadedAssembly:
    """Load 2+ STEP files and combine them into a single target ``LoadedAssembly``.

    Each file's ``node_id``, ``part_id``, and ``prototype_id`` are prefixed with
    ``file<index>:<stem>::`` so label addresses starting at ``0:1:1:1`` in
    different STEP files never collide downstream.
    """
    paths = [Path(p) for p in step_paths]
    if not paths:
        raise ValueError("step_paths must contain at least one STEP file")

    combined_roots: list[AssemblyNode] = []
    combined_parts: list[PartInstance] = []

    for idx, path in enumerate(paths):
        loaded = load_assembly(path, unify_faces=unify_faces)
        prefix = f"file{idx}:{loaded.source_path.stem}"
        _namespace_assembly(loaded, prefix)
        combined_roots.extend(loaded.roots)
        combined_parts.extend(loaded.parts)

    return LoadedAssembly(
        source_path=paths[0],
        source_paths=paths,
        roots=combined_roots,
        parts=combined_parts,
    )


def load_step(
    step_path: str | Path,
    *,
    unify_faces: bool = True,
) -> list[PartInstance]:
    """Load a STEP file and return its flattened list of ``PartInstance``s."""
    return load_assembly(step_path, unify_faces=unify_faces).parts
