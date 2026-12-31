"""Shared data contracts for the auto-mating pipeline.

Two kinds of objects live here:

* ``PartInstance`` - a plain dataclass that holds live OpenCASCADE shapes.
  It is never serialized, so it does not import OCP (shapes are typed ``Any``).
* Everything else - pydantic models that are pure data and go straight into
  ``report.json``.

Conventions: lengths in mm, angles in degrees, vectors as 3-tuples in the
world frame of the target STEP file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec3 = tuple[float, float, float]

SurfaceType = Literal["plane", "cylinder", "cone", "sphere", "torus", "other"]
Convexity = Literal["convex", "concave", "flat", "unknown"]
EdgeConvexity = Literal["convex", "concave", "smooth"]
RelationKind = Literal[
    "plane_plane", "plane_line", "line_line", "point_plane", "point_line", "point_point"
]
RelationRole = Literal["tight", "contact"]
FitType = Literal["interference_fit", "exact_fit", "clearance_fit"]
FreeDofs = Literal["rigid", "prismatic", "revolute", "cylindrical", "planar", "other"]


class _Model(BaseModel):
    """Base: reject unknown fields so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------
# Kernel-side (never serialized)
# --------------------------------------------------------------------------
@dataclass
class PartInstance:
    """One placed part in the target (or the query) STEP file.

    ``shape`` / ``faces`` are OCP ``TopoDS_*`` objects (typed ``Any`` here to keep
    this module free of OCP imports). ``faces[i]`` is the logical face with
    ``face_id == i``.
    """

    part_id: str  # assembly instance path, e.g. "0:1:3/0:1:7"
    part_name: str
    prototype_id: str  # instances of the same prototype share face ids
    location_4x4: np.ndarray  # prototype frame -> world frame
    shape: Any
    faces: list[Any] = field(default_factory=list)
    # logical face id -> original STEP face indices merged into it
    face_origin_map: dict[int, list[int]] = field(default_factory=dict)
    # logical face id -> native STEP/XCAF RGB color in [0, 1] (when present)
    face_colors: dict[int, Vec3] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.location_4x4 = np.asarray(self.location_4x4, dtype=float)
        if self.location_4x4.shape != (4, 4):
            raise ValueError("location_4x4 must be a 4x4 matrix")


# --------------------------------------------------------------------------
# Tolerances
# --------------------------------------------------------------------------
class Tolerances(_Model):
    """Every threshold in one place; CLI flags override these defaults."""

    angle_deg: float = Field(0.05, gt=0)
    tight_dist_mm: float = Field(1e-3, gt=0)
    exact_gap_mm: float = Field(0.01, ge=0)
    clearance_max_mm: float = Field(0.5, gt=0)
    interference_max_mm: float = Field(0.05, ge=0)
    min_overlap_ratio: float = Field(0.3, ge=0, le=1)
    max_collision_mm3: float = Field(1e-3, ge=0)

    @model_validator(mode="after")
    def _check_order(self) -> "Tolerances":
        if self.exact_gap_mm > self.clearance_max_mm:
            raise ValueError("exact_gap_mm must be <= clearance_max_mm")
        if self.exact_gap_mm > self.interference_max_mm:
            raise ValueError("exact_gap_mm must be <= interference_max_mm")
        return self


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
class FaceDescriptor(_Model):
    """Pose-dependent description of one logical face (world frame)."""

    part_id: str
    part_name: str
    face_id: int = Field(ge=0)  # logical face id
    surface_type: SurfaceType
    # plane: outward normal; cylinder/cone/torus: unit axis (sign-canonicalized)
    direction: Vec3
    # point on plane / point on axis / sphere centre / cone apex
    origin: Vec3
    radius: float | None = Field(None, gt=0)
    minor_radius: float | None = Field(None, gt=0)  # torus tube radius
    half_angle_deg: float | None = Field(None, gt=0, lt=90)
    area: float = Field(ge=0)
    bbox_min: Vec3
    bbox_max: Vec3
    convexity: Convexity = "unknown"
    # neighbour face_id -> dihedral type of the shared edge
    adjacent: dict[int, EdgeConvexity] = Field(default_factory=dict)
    sample_points: list[Vec3] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_surface_params(self) -> "FaceDescriptor":
        t = self.surface_type
        if t in ("cylinder", "sphere", "torus") and self.radius is None:
            raise ValueError(f"{t} requires radius")
        if t == "torus" and self.minor_radius is None:
            raise ValueError("torus requires minor_radius")
        if t == "cone" and self.half_angle_deg is None:
            raise ValueError("cone requires half_angle_deg")
        return self

    @property
    def key(self) -> tuple[str, int]:
        """Globally unique (part_id, face_id) identity."""
        return (self.part_id, self.face_id)


class PairwiseRelation(_Model):
    """Pose-invariant relation between two query faces (indices into the group)."""

    idx_a: int = Field(ge=0)
    idx_b: int = Field(ge=0)
    kind: RelationKind
    angle_deg: float = Field(ge=0, le=180)
    # None when geometrically undefined (e.g. non-parallel planes)
    distance_mm: float | None = None
    role: RelationRole = "tight"
    edge_type: Literal["convex", "concave", "smooth", "none"] = "none"

    @model_validator(mode="after")
    def _check_indices(self) -> "PairwiseRelation":
        if self.idx_a >= self.idx_b:
            raise ValueError("idx_a must be < idx_b (canonical pair order)")
        return self


class GroupSignature(_Model):
    query_part_id: str
    query_faces: list[FaceDescriptor] = Field(min_length=1)
    relations: list[PairwiseRelation] = Field(default_factory=list)
    anchor_idx: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> "GroupSignature":
        n = len(self.query_faces)
        if self.anchor_idx >= n:
            raise ValueError("anchor_idx out of range")
        for r in self.relations:
            if r.idx_b >= n:
                raise ValueError("relation index out of range")
        return self


# --------------------------------------------------------------------------
# Matching results
# --------------------------------------------------------------------------
class CandidateGroup(_Model):
    """Matcher output: query face index -> (target part_id, target face_id)."""

    face_mapping: dict[int, tuple[str, int]]
    part_ids: list[str] = Field(default_factory=list)  # sorted, unique

    @model_validator(mode="after")
    def _fill_part_ids(self) -> "CandidateGroup":
        self.part_ids = sorted({p for p, _ in self.face_mapping.values()})
        return self

    @property
    def physical_key(self) -> frozenset[tuple[str, int]]:
        return frozenset(self.face_mapping.values())


class ContactResult(_Model):
    query_face_id: int
    target_part_id: str
    target_face_id: int
    signed_gap_mm: float  # > 0 clearance, < 0 interference
    overlap_ratio: float = Field(1.0, ge=0, le=1)
    angle_error_deg: float = Field(0.0, ge=0)


class MateMatch(_Model):
    instance_id: int = Field(ge=0)
    part_ids: list[str] = Field(min_length=1)  # ALL target parts involved
    part_names: list[str] = Field(default_factory=list)
    contacts: list[ContactResult] = Field(min_length=1)
    fit_type: FitType
    free_dofs: FreeDofs
    free_axes: list[Vec3] = Field(default_factory=list)
    max_gap_mm: float
    min_gap_mm: float
    residual_error: float = Field(ge=0)
    transform_4x4: list[list[float]]  # query frame -> target world frame
    collision_volume_mm3: float = Field(0.0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "MateMatch":
        t = self.transform_4x4
        if len(t) != 4 or any(len(row) != 4 for row in t):
            raise ValueError("transform_4x4 must be 4x4")
        if self.min_gap_mm > self.max_gap_mm:
            raise ValueError("min_gap_mm must be <= max_gap_mm")
        return self

    @property
    def physical_key(self) -> frozenset[tuple[str, int]]:
        """Dedup identity: frozenset((part_id, face_id) for each contact)."""
        return frozenset((c.target_part_id, c.target_face_id) for c in self.contacts)


class RunReport(_Model):
    """Top-level content of report.json."""

    query_step: str
    query_face_ids: list[int]
    target_step: str
    tolerances: Tolerances
    timings_s: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    matches: list[MateMatch] = Field(default_factory=list)
    by_part: dict[str, list[int]] = Field(default_factory=dict)  # part_id -> instance_ids

    @model_validator(mode="after")
    def _build_by_part(self) -> "RunReport":
        by_part: dict[str, list[int]] = {}
        for m in self.matches:
            for pid in m.part_ids:
                by_part.setdefault(pid, []).append(m.instance_id)
        self.by_part = {k: sorted(v) for k, v in sorted(by_part.items())}
        return self
