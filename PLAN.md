# PLAN.md — CAD Auto-Mating Engine (`cad-automate-brep`)

> **Status:** v2 (Living Blueprint). Update the checkboxes and tolerance values as modules are verified.
> **Changelog v2:** type-aware pairwise relations, fit class kept separate from kinematic DOFs, mirror-image guard, face-overlap and collision verification, clearance-aware tolerances, per-face signed gaps, split-face merging, edge convexity, prototype reuse, **multi-part match groups**, kernel/pure-math layering, golden tests.

---

## 1. Problem Statement
Build a deterministic, pose-invariant B-Rep auto-mating engine. It takes a **single-part STEP file** (the *query part*), a list of **selected face IDs** on that part, and a **target STEP file** (single part, sub-assembly or full assembly). It finds **every** place in the target where the selected face group can mate, and reports **every target part involved** in each match.

### Core Requirements
- **Arbitrary selections:** no hardcoded hole/fastener rules; works for any user-selected face group.
- **Multi-surface support:** planes, cylinders, cones, spheres, tori. Freeform B-splines are classified `"other"` and skipped with a warning.
- **Group-level geometry:** faces are matched as a coupled group (relative angles, distances, radii, edge convexity), never independently.
- **Fit classification (from the signed gap only):** `interference_fit` (gap < 0), `exact_fit` (gap ≈ 0), `clearance_fit` (controlled positive gap).
- **Kinematic freedom (from geometry only):** report the DOFs that remain after mating (`rigid`, `prismatic`, `revolute`, `cylindrical`, `planar`). Example: a pin in a bore at exact fit can still rotate and slide; a vice jaw slides along its ways.
- **Pose invariance:** matches are found regardless of 3D position or rotation, but **mirror images are rejected** (a left-hand part must not match a right-hand slot).
- **Exhaustive multi-instance recall:** returns *every* distinct physical match (e.g. all 3–4 key slots in a chuck) with no duplicate symmetric permutations and no false positives.
- **Multi-part match groups:** one match instance may span **several target parts**. Example: a key's side walls sit in a shaft keyway while its top sits in a hub keyway, or a pin passes through 2 plates. Across the whole run, matches may land on many different parts (e.g. 4 parts each have a matching feature). The output highlights **all involved parts and their matched faces**.

### Non-Goals (v1)
- Freeform/B-spline surface matching.
- Deformable parts (belts, springs, seals).
- Motion simulation beyond reporting free DOFs.

---

## 2. Key Definitions (read this first)

| Term | Meaning |
|---|---|
| **Query part** | The single part the user picked faces on. |
| **Query group** | The selected faces on the query part (`k` faces). |
| **Target part** | One part *instance* in the target STEP (identified by its assembly path, not its name). |
| **Logical face** | One face after merging split faces that lie on the same surface (e.g. two half-cylinders → one bore). All matching uses logical faces. |
| **Primitive** | The infinite geometric object behind a face: plane → `Plane(n, p)`, cylinder → `Line(a, c) + r`, cone → `Line + apex + half_angle`, sphere → `Point + r`, torus → `Line + center + R, r`. |
| **Contact pair** | One query face ↔ one target face that touch in the mated pose. |
| **Signed gap `g`** | Distance between a contact pair in the aligned pose, measured along the contact normal. `g > 0` means clearance, `g < 0` means interference (penetration). |
| **Match instance** | One rigid placement `(R, t)` of the query part plus its set of contact pairs. Its target faces may belong to **one or more** target parts. |
| **Physical identity of a match** | `frozenset((part_id, logical_face_id) for every contact pair)`. Used for deduplication. |

---

## 3. System Architecture & Data Flow

The pipeline stays strictly `loader → features → signature → matcher → alignment → dedup → reporter` (AGENTS.md §3). **Surface verification** (face overlap and global collision) lives *inside* the alignment stage as its second half, `alignment/verify.py`, so the pipeline contract is unchanged.

```text
[Query STEP + Selected Face IDs + Target STEP]
                          │
                          ▼
 (1) Loader                 [loading/loader.py]                         (OCP)
     - Read STEP via XCAF, force units = mm
     - Walk assembly tree -> part instances (part_id = instance path)
     - Reuse prototypes: identical shapes extracted once, placed by TopLoc_Location
     - Merge split faces (ShapeUpgrade_UnifySameDomain) -> logical faces
     - Deterministic face_id via TopExp.MapShapes_s on the unified shape
                          │
                          ▼
 (2) Feature Extractor      [features/extractor.py]                     (OCP)
     - Primitive + parameters per logical face (radius, half-angle, ...)
     - Outward normal honoring TopAbs_REVERSED; face convexity
     - Edge dihedral convexity between adjacent faces (convex/concave/smooth)
     - Area, bounding box, sample points (for later overlap tests)
     - Cache descriptors to disk keyed by file hash
                          │
                          ▼
 (3) Signature Builder      [features/signature.py]                     (pure numpy)
     - Type-aware pairwise relations between query primitives
     - Mark each relation "tight" (internal geometry) or "contact-loose"
                          │
                          ▼
 (4) Matcher                [matching/matcher.py]                       (pure numpy)
     - Unary pruning: complementary type, opposite convexity, radius window
     - Anchor-first backtracking over ALL target faces (any part)
     - Spatial pruning: only faces near the anchor are searched
     - Output: CandidateGroups (may span multiple parts; superset allowed)
                          │
                          ▼
 (5) Alignment & Verify     [matching/alignment.py, matching/verify.py]
     5a (numpy)  Rotation: Wahba/SVD with det(R)=+1 (mirror guard)
                 Translation: least squares A·t=b; null-space -> free DOFs
                 Per-face signed gaps -> fit class
     5b (OCP)    Face-overlap check (BRepClass_FaceClassifier)
                 Global collision check vs. every nearby target part
                 (BRepExtrema_DistShapeShape / BRepAlgoAPI_Common)
     - Output: verified MateMatches or rejection with a reason
                          │
                          ▼
 (6) Dedup                  [matching/dedup.py]                         (pure numpy)
     - Key = frozenset((part_id, logical_face_id))
     - Keep the lowest-residual permutation per key; keep all distinct keys
     - Deterministic sorting + sequential instance_id
                          │
                          ▼
 (7) Reporter & CLI         [viz/reporter.py, cli.py]                   (OCP)
     - Terminal table + report.json (matches grouped per instance & per part)
     - Colored STEP/GLB: every involved target part highlighted,
       one color per instance; query ghost placed at each instance pose
     - PNG renders
```

### Layering rule
Only `loader`, `extractor`, `verify` and `reporter` import OCP. `signature`, `matcher`, the alignment math and `dedup` work on plain `FaceDescriptor` data, so their unit tests run in milliseconds with hand-built descriptors. STEP fixtures are then used for the integration tests of every module (AGENTS.md §4).

```mermaid
flowchart LR
    subgraph OCP["OCP kernel layer"]
        L["loader"]
        E["extractor"]
        V["verify"]
        R["reporter"]
    end
    subgraph PURE["Pure numpy layer"]
        S["signature"]
        M["matcher"]
        A["alignment math"]
        D["dedup"]
    end
    L --> E --> S --> M --> A --> V --> D --> R
```

---

## 4. Repository Layout

```text
cad-automate-brep/
├── AGENTS.md
├── PLAN.md
├── README.md
├── pyproject.toml                 # name = "cad-automate-brep", [build-system] for src layout
├── docs/                          # git-ignored personal notes & MEMORY.md
├── Test-Cad/                      # git-ignored large real CAD files (or Git LFS)
├── src/
│   └── cad_automate/
│       ├── __init__.py
│       ├── schemas.py             # shared contracts + Tolerances
│       ├── loading/               # named "loading", not "io" (avoids clash with stdlib io)
│       │   └── loader.py          # Module 1
│       ├── features/
│       │   ├── extractor.py       # Module 2
│       │   └── signature.py       # Module 3
│       ├── matching/
│       │   ├── matcher.py         # Module 4
│       │   ├── alignment.py       # Module 5a
│       │   ├── verify.py          # Module 5b
│       │   └── dedup.py           # Module 6
│       ├── viz/
│       │   ├── tessellator.py     # GUI Phase 1: BRepMesh + edges + XCAF colors
│       │   ├── inspector.py       # GUI Phase 1: FastAPI CAD Inspector server
│       │   ├── static/            # GUI Phase 1: Three.js 3D viewport + tree UI
│       │   └── reporter.py        # Module 7
│       └── cli.py                 # typer: `match`, `list-faces`
└── tests/
    ├── generate_fixtures.py       # Module 0
    ├── fixtures/                  # small synthetic .step files
    ├── golden/                    # hand-labelled expected results per scenario
    └── test_*.py                  # one pytest file per module
```

---

## 5. Shared Data Contracts (`schemas.py`)
Lock these structures before writing any matching logic. Use **dataclasses** for objects holding OCP shapes (never serialized). Use **pydantic** for everything that goes into `report.json`.

### Kernel-side (dataclasses, never serialized)
- **`PartInstance`**: `part_id: str` (assembly path, e.g. `"0:1:3/0:1:7"`), `part_name: str`, `prototype_id: str`, `location_4x4: np.ndarray`, `shape: TopoDS_Shape`, `faces: list[TopoDS_Face]` (index = `logical_face_id`), `face_origin_map: dict[int, list[int]]` (logical face → original STEP face indices).

### Data-side (pydantic)
- **`FaceDescriptor`**
  - `part_id: str`, `part_name: str`, `face_id: int` (logical)
  - `surface_type: Literal["plane", "cylinder", "cone", "sphere", "torus", "other"]`
  - `direction: tuple[float, float, float]` (plane: outward normal; axis types: unit axis, sign-canonicalized)
  - `origin: tuple[float, float, float]` (point on plane / axis point / center / apex)
  - `radius: float | None`, `minor_radius: float | None`, `half_angle_deg: float | None`
  - `area: float`, `bbox_min`, `bbox_max`
  - `convexity: Literal["convex", "concave", "flat", "unknown"]`
  - `adjacent: dict[int, Literal["convex", "concave", "smooth"]]` (neighbor face_id → edge dihedral type)
  - `sample_points: list[tuple[float, float, float]]` (for the overlap check)
- **`PairwiseRelation`**
  - `idx_a: int`, `idx_b: int`
  - `kind: Literal["plane_plane", "plane_line", "line_line", "point_plane", "point_line", "point_point"]`
  - `angle_deg: float` (folded to `[0, 90]` for unsigned axes)
  - `distance_mm: float | None` (only when geometrically defined, see Module 3)
  - `role: Literal["tight", "contact"]`
  - `edge_type: Literal["convex", "concave", "smooth", "none"]`
- **`GroupSignature`**: `query_part_id`, `query_faces: list[FaceDescriptor]`, `relations: list[PairwiseRelation]`, `anchor_idx: int`.
- **`CandidateGroup`**: `face_mapping: dict[int, tuple[str, int]]` (query face → `(target part_id, target face_id)`), `part_ids: list[str]` (sorted, unique).
- **`ContactResult`**: `query_face_id`, `target_part_id`, `target_face_id`, `signed_gap_mm`, `overlap_ratio`, `angle_error_deg`.
- **`MateMatch`**
  - `instance_id: int`
  - `part_ids: list[str]`, `part_names: list[str]` (**all target parts involved**, sorted)
  - `contacts: list[ContactResult]`
  - `fit_type: Literal["interference_fit", "exact_fit", "clearance_fit"]` (worst contact)
  - `free_dofs: Literal["rigid", "prismatic", "revolute", "cylindrical", "planar", "other"]`
  - `free_axes: list[tuple[float, float, float]]` (in target frame)
  - `max_gap_mm`, `min_gap_mm`, `residual_error` (angular error + gap spread, **not** the raw lstsq residual)
  - `transform_4x4: list[list[float]]` (query part frame → target world frame)
  - `collision_volume_mm3: float`
- **`Tolerances`** (one place for every threshold; CLI flags override it)
  - `angle_deg = 0.05`, `tight_dist_mm = 1e-3`, `exact_gap_mm = 0.01`
  - `clearance_max_mm = 0.5`, `interference_max_mm = 0.05`
  - `min_overlap_ratio = 0.3`, `max_collision_mm3 = 1e-3`
- **`RunReport`**: inputs, tolerances, timings, warnings (skipped `"other"` faces), `matches: list[MateMatch]`, `by_part: dict[part_id, list[instance_id]]`.

---

## 6. Module-by-Module Roadmap

### [ ] Module 0 — Synthetic STEP Test Fixtures
- **File:** `tests/generate_fixtures.py`
- **Goal:** build small `.step` files programmatically with OCP. Fixtures are written as **real XCAF assemblies** (`STEPCAFControl_Writer`) with reused prototypes at different locations, so the loader's tree walk is tested for real.
- **Fixtures:**
  1. `f0_key_slots.step`: square key + disk with **3 identical slots at non-axis-aligned angles** (37°, 157°, 277°) + 1 wrong-width decoy + 1 **mirrored** (chiral) decoy. Tests: exact fit, recall, dedup, mirror guard.
  2. `f1_pin_bores.step`: pin + block with 1 exact bore, 1 clearance bore, 1 interference bore, and 1 bore **split into two half-cylinder faces**. Tests: radius windows, signed gaps, face merging, `cylindrical` DOF.
  3. `f2_vice_slide.step`: jaw + slideway with a controlled clearance. Tests: parallel-plane mates, `prismatic` DOF.
  4. `f3_no_overlap_decoy.step`: two opposite planes at the right spacing whose patches **don't overlap**. Tests: overlap check.
  5. `f4_multipart_key.step`: shaft (keyway) + hub (keyway) as **2 separate parts**, plus a 2nd identical shaft+hub pair placed elsewhere, plus 2 extra parts each with a single matching keyway. Tests: one match spanning 2 parts, and matches on 4+ different parts in one run.
- **Verification Gate:** all fixtures reload cleanly. Expected part/face counts and dimensions are asserted in `tests/test_fixtures.py`.

### [ ] Module 1 — STEP Loader & Assembly Tree Walker
- **File:** `loading/loader.py`
- **Input:** `step_path: Path`
- **Output:** `list[PartInstance]`
- **Key Guardrails:**
  - Read with `STEPCAFControl_Reader` (keeps assembly structure, names, colors). Force the length unit to mm.
  - `part_id` = label path in the assembly tree (unique per instance). Never key on names.
  - Group instances by prototype. Unify the prototype once with `ShapeUpgrade_UnifySameDomain`, then index its faces with `TopExp.MapShapes_s`, so all instances of a prototype share face IDs.
  - Flat STEP files (a single solid or compound without assembly structure) → split into solids and treat each solid as one part.
- **Verification Gate (`tests/test_loader.py`):** correct part/face counts on `f0`, `f1`, `f4`; the split bore in `f1` becomes **1** logical face; two runs produce identical IDs.

### [ ] Module 2 — B-Rep Feature Extractor
- **File:** `features/extractor.py`
- **Input:** `PartInstance` → **Output:** `list[FaceDescriptor]` (world frame, prototype features × location)
- **Key Guardrails:**
  - Classify with `BRepAdaptor_Surface.GetType()`. Planes/cylinders/cones/spheres/tori are kept; anything else → `"other"` + warning.
  - Outward normal: flip it if `face.Orientation() == TopAbs_REVERSED`. Cylinder convexity: compare the outward normal at a sample point with the radial direction (pointing away from the axis = convex/peg, toward it = concave/bore).
  - Edge dihedral: for each shared edge, compare the two outward normals and the edge tangent at its midpoint → `convex` / `concave` / `smooth`.
  - Canonicalize axis signs (e.g. first non-zero component positive) so descriptors are deterministic.
  - Cache results as JSON in `outputs/.cache/<sha256>.json`.
- **Verification Gate (`tests/test_extractor.py`):** peg = convex with exact radius; bore = concave; planar normals point out of the solid; key side-to-side edges = convex, slot wall-to-floor edges = concave.

### [ ] GUI Phase 1 — Interactive CAD Inspector (after Module 2)
- **Files:** `viz/tessellator.py`, `viz/inspector.py`, `viz/static/` (FastAPI + Three.js local web app)
- **Goal (built now):** visually inspect and verify Module 1 (assembly tree, unified faces, native STEP/XCAF colors) and Module 2 (primitive features, outward normals, face convexity, edge dihedrals) on real STEP files, and serve as the reusable front-end shell for the full software.
- **Included in Phase 1:**
  - Load single/multi-part STEP files (workspace quick-picker + drag-and-drop upload).
  - CAD-style Assembly → Part → Feature tree with show/hide toggles and search.
  - Shaded 3D viewport with native STEP/XCAF colors and crisp B-Rep crease edges.
  - Bidirectional pointer hover & click highlighting (3D face ↔ tree node) plus live `FaceDescriptor` property inspector.
  - Debug overlays: outward normal arrows, face convexity coloring, and edge dihedral coloring (`convex` / `concave` / `smooth`).
  - Multi-face selection (`Copy Face IDs`) ready for Module 3+.
- **Deferred to Phase 2 (Module 7):** interactive "Find Mates" execution, match-instance highlighting, fit/DOF/gap panels, and report/STEP/GLB export inside the same GUI.
- **Verification Gate (`tests/test_inspector.py`):** tessellation produces valid meshes/edges/XCAF colors; FastAPI endpoints return tree, descriptors, and meshes cleanly.

### [ ] Module 3 — Query Group Signature Builder
- **File:** `features/signature.py`
- **Input:** selected `list[FaceDescriptor]` → **Output:** `GroupSignature`
- **Relation rules (type-aware):**

  | Pair | Always | Only when defined |
  |---|---|---|
  | plane–plane | angle of normals ∈ [0°, 180°] | signed offset, if (anti)parallel |
  | plane–line | angle(n, axis) | axis-to-plane distance, if axis ∥ plane |
  | line–line | angle ∈ [0°, 90°] | axis distance if parallel; common-perpendicular distance if skew |
  | point–plane / point–line / point–point | distance | — |

- **Role:** distances that cross a future contact (e.g. key width between its two side faces) = `contact` (loose). Everything else = `tight`.
- **Anchor:** the most selective face (rarest type, then largest area).
- **Verification Gate (`tests/test_signature.py`):** a random rigid transform of the key gives an identical signature within `1e-6`. **Known limitation, tested on purpose:** the signature of a mirrored key is also identical (handled in Module 5).

### [ ] Module 4 — Candidate Pruning & Group Matcher
- **File:** `matching/matcher.py`
- **Input:** `GroupSignature`, `list[FaceDescriptor]` for **all** target parts, `Tolerances`
- **Output:** `list[CandidateGroup]` (may span several parts; superset allowed)
- **Key Guardrails:**
  - **Unary filter:** complementary type (plane↔plane, cylinder↔cylinder, cone↔cone, sphere↔sphere, torus↔torus), opposite convexity, radius within `[r − interference_max, r + clearance_max]`.
  - **Anchor-first backtracking:** take each anchor candidate, then add query faces one at a time, keeping only target faces whose relations to already-matched faces satisfy the signature (`tight` → tight tolerance; `contact` → signed window `−interference_max ≤ Δ ≤ clearance_max`).
  - **Multi-part:** candidate faces come from *any* part, limited to parts whose bounding box lies within the query part's size of the anchor face (spatial pruning with a KD-tree on face centroids).
  - Edge convexity is a **soft score**: convex query edge ↔ concave target edge adds confidence; a mismatch doesn't reject.
  - Exclude the query part itself if it appears in the target (matched by geometric hash: face count + sorted areas + volume).
- **Verification Gate (`tests/test_matcher.py`):** on `f0`, the true 3 slots are all present (decoys may also be present at this stage). On `f4`, the shaft+hub groups appear with 2 `part_ids` each.

### [ ] Module 5 — Rigid Alignment, Fit Classification & Surface Verification
- **Files:** `matching/alignment.py` (5a, numpy), `matching/verify.py` (5b, OCP)
- **Input:** `GroupSignature`, `CandidateGroup`, `Tolerances` (+ shapes for 5b)
- **Output:** verified `list[MateMatch]`; rejections are logged with a reason
- **5a — Alignment math:**
  1. **Rotation:** pair up the directions (plane normals: query `n_q` ↔ target `−n_t`, because contact faces face each other; axes ↔ axes, trying both signs). Solve Wahba's problem by SVD. **Force `det(R) = +1`** and reject if the angular residual > `angle_deg` (this is the **mirror guard**). If all directions are parallel, one rotation stays free.
  2. **Translation:** stack the linear rows of `A·t = b`: plane contact `n_t·(R p_q + t − p_t) = 0` (1 row), coaxial `(I − a aᵀ)(R c_q + t − c_t) = 0` (2 rows), point `R c_q + t − c_t = 0` (3 rows). Clearance faces are expected to leave a residual, so solve with **centering**: for opposing plane pairs (slot walls), put the query midway between them, then measure the gaps.
  3. **Free DOFs:** the null-space of `A` plus any free rotation → `rigid / prismatic / revolute / cylindrical / planar`.
  4. **Per-face signed gap → fit class:**

     | Signed gap `g` | Class |
     |---|---|
     | `g < −interference_max` | reject (collision) |
     | `−interference_max ≤ g < −exact_gap` | `interference_fit` |
     | `|g| ≤ exact_gap` | `exact_fit` |
     | `exact_gap < g ≤ clearance_max` | `clearance_fit` |
     | `g > clearance_max` | reject (not in contact) |

     The group's `fit_type` is the **worst** contact (interference > exact > clearance).
- **5b — Surface verification (survivors only, because it is expensive):**
  - **Overlap:** transform the query sample points and project them onto the target face. `BRepClass_FaceClassifier` checks whether each projected point lies inside the trimmed face boundary. Require `overlap_ratio ≥ min_overlap_ratio`.
  - **Collision:** place the query solid at `(R, t)` and intersect it with every target part whose bbox overlaps it (`BRepAlgoAPI_Common` volume, or a quick `BRepExtrema_DistShapeShape` pre-check). Reject if the volume > `max_collision_mm3` (ignoring the intended interference contacts).
- **Verification Gate (`tests/test_alignment.py`, `tests/test_verify.py`):** `f0` slots → `exact_fit`, `rigid`; mirrored decoy rejected (det guard); wrong-width decoy rejected. `f1` → exact / clearance / interference bores labelled correctly, DOF = `cylindrical`. `f2` → `clearance_fit`, `prismatic`. `f3` → rejected by overlap.

### [ ] Module 6 — Multi-Instance Deduplication
- **File:** `matching/dedup.py`
- **Input:** raw `list[MateMatch]` → **Output:** deduplicated list
- **Key Guardrails:**
  - Key = `frozenset((part_id, face_id) for each contact)`. This works for single-part and multi-part matches alike.
  - Keep the lowest `residual_error` per key (symmetric rotations of a square key collapse to 1).
  - Distinct keys are always kept, even when they're on the same part (the 3 chuck slots) or on different parts (the 4 keyways in `f4`).
  - Sort deterministically (by first part_id, then sorted face ids) and assign sequential `instance_id`.
- **Verification Gate (`tests/test_dedup.py`):** 4 rotated hits on one slot → 1; `f0` total = 3; `f4` total = expected count, with the 2-part instances intact.

### [ ] Module 7 — Reporting, Highlighted Renders & CLI
- **Files:** `viz/reporter.py`, `cli.py`
- **CLI commands:**
  - `list-faces <part.step>`: table of face_id, type, radius, area, centroid (plus an optional labelled PNG), so users can pick face IDs.
  - `match <query.step> --faces 3,7,12 <target.step> [--clearance-max 0.5 ...] [--out outputs/<run>]`
- **Outputs:**
  - **Terminal table:** `instance_id | part_names | matched faces (part:face) | fit_type | free_dofs | min/max gap`.
  - **`report.json`** (`RunReport`): matches grouped **per instance** and **per part** (`by_part`), so "which parts are involved" is a direct lookup.
  - **`highlighted.step` / `highlighted.glb`:** the full target with **every involved part highlighted**; matched faces colored per instance (one color per instance, the same color on all parts of that instance); uninvolved parts greyed/transparent; an optional ghost copy of the query part at each instance pose. Built with `XCAFDoc_ColorTool` + `RWGltf_CafWriter`.
  - **PNG renders:** overview + one close-up per instance (offscreen VTK; dependency to be added).
  - **GUI Phase 2 (`viz/inspector.py` + `viz/static/`):** plug Modules 3–6 into the existing CAD Inspector GUI so users can select query faces in 3D, run matching, and inspect highlighted match instances, fit classes, free DOFs, and signed gaps interactively.
- **Verification Gate:** one `uv run cad-automate match ...` command runs end to end on `f4` and reproduces `tests/golden/f4.json` exactly.

---

## 7. Evaluation Test Matrix
Each scenario has a hand-labelled `tests/golden/scenario_X.json` (expected instances, parts, fit, DOFs) so "zero false positives" can actually be checked.

- [ ] **Scenario 1:** Chuck + Key (`WM290V_RedrawStart.stp` sub-assembly): multi-instance exact fit, `rigid`.
- [ ] **Scenario 2:** Bench Vice Jaw + Body: `clearance_fit`, `prismatic` on parallel guideways.
- [ ] **Scenario 3:** Keyed Shaft + Hub (**multi-part**): a key matching shaft keyway + hub keyway as one instance spanning 2 parts.
- [ ] **Scenario 4:** Pulley on Motor Shaft: cylinder bore + key/flat (+ cone/torus groove faces if present). *(The belt was dropped because its faces are freeform, which is out of scope.)*
- [ ] **Stress Test:** full `WM290V_RedrawStart.stp` with a time budget (target `< 60 s` with a warm cache), zero false positives against the golden file, and recall across **all** parts containing the feature.

---

## 8. Build Order
1. Write `schemas.py` + Module 0 fixtures.
2. Build Modules 1 & 2 (`loader`, `extractor`), then **GUI Phase 1** (`viz/inspector`) to visually verify assembly trees, native colors, features, normals, and dihedrals on real STEP files.
3. **Planes-only vertical slice:** Modules 3 → 7 (including **GUI Phase 2**) working minimally on `f2` and `f0`, to prove the contracts end to end.
4. Widen to cylinders (`f1`), then multi-part (`f4`), then cones/tori.
5. Run the real-CAD scenarios and the stress test.

One module per task (AGENTS.md §4). Each step finishes only when `uv run pytest` passes.

---

## 9. Known Limitations & Risks
- Freeform surfaces are skipped. Matches that depend on them are missed (reported as warnings).
- Very loose tolerances (`clearance_max`) increase candidates and runtime.
- Fully symmetric parts (e.g. a sphere in a socket) have an undefined orientation. The transform is reported with `free_dofs` describing the freedom.
- Exporter quirks (wrong units, broken orientation flags) are mitigated by forcing mm and `ShapeFix_Shape`, not eliminated.

---

## 10. Final Deliverables Checklist
- [ ] Private GitHub repo (`cad-automate-brep`) with clean history, `pyproject.toml` + `uv.lock`; large CAD files git-ignored or in LFS.
- [ ] `README.md` with exact `uv` setup and CLI instructions (`list-faces`, `match`).
- [ ] Short engineering write-up: matching semantics, fit vs DOF, failure modes, next steps.
- [ ] `report.json` + highlighted STEP/GLB + PNG renders for all scenarios, matching the golden files.
