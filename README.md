# `cad-automate-brep` — Deterministic B-Rep Auto-Mating Engine

A deterministic, pose-invariant B-Rep auto-mating engine built on OpenCASCADE (`cadquery-ocp`) and NumPy. Given a single-part STEP file with user-selected mating faces and a target assembly STEP file, it locates every valid mating instance across single or multiple target parts, classifies each fit (`interference_fit`, `exact_fit`, `clearance_fit`) from aligned signed gaps, and reports remaining kinematic degrees of freedom.

> **Current Progress (through GUI Phase 1):** Shared schemas (`schemas.py`), **Module 1 (STEP Loader & Assembly Tree Walker)**, **Module 2 (B-Rep Feature Extractor)**, and **GUI Phase 1 (Interactive 3D CAD Inspector)** are implemented and verified (`26/26` `pytest` tests passing). Modules 3–7 (signature, matcher, rigid alignment & verification, deduplication, CLI/reporter) are next.

---

## Architecture

The engine enforces a strict separation between the **OpenCASCADE (`OCP`) kernel layer** and the **pure NumPy geometry layer**, so downstream matching and alignment math can be tested in milliseconds without touching the CAD kernel.

```mermaid
flowchart LR
    subgraph OCP["OCP Kernel Layer"]
        L["1. Loader ✅<br/>loading/loader.py"]
        E["2. Extractor ✅<br/>features/extractor.py"]
        V["5b. Verify ⬜<br/>matching/verify.py"]
        R["7. Reporter & CLI ⬜<br/>viz/reporter.py"]
    end

    subgraph GUI["Interactive CAD Inspector"]
        G1["GUI Phase 1 ✅<br/>viz/tessellator.py<br/>viz/inspector.py"]
    end

    subgraph PURE["Pure NumPy Layer"]
        S["3. Signature ⬜<br/>features/signature.py"]
        M["4. Matcher ⬜<br/>matching/matcher.py"]
        A["5a. Alignment ⬜<br/>matching/alignment.py"]
        D["6. Dedup ⬜<br/>matching/dedup.py"]
    end

    L --> E
    E --> G1
    E --> S --> M --> A --> V --> D --> R
```

### Completed Modules
- **`schemas.py`** — Pydantic data contracts (`FaceDescriptor`, `PairwiseRelation`, `GroupSignature`, `CandidateGroup`, `MateMatch`, `RunReport`, `Tolerances`) and kernel-side dataclasses (`PartInstance`).
- **`loading/loader.py` (Module 1)** — XCAF STEP reader with forced `mm` units, full assembly tree walking, unique path-based `part_id`, prototype reuse, `ShapeFix_Shape` repair, `ShapeUpgrade_UnifySameDomain` split-face merging, and multi-STEP loading.
- **`features/extractor.py` (Module 2)** — Analytical surface classification (`plane`, `cylinder`, `cone`, `sphere`, `torus`, plus `"other"` with warnings), outward normals honoring `TopAbs_REVERSED`, canonicalized axis signs, face convexity, shared-edge dihedral classification (`convex`, `concave`, `smooth`), trimmed-face sample points, and SHA-256 disk caching.
- **`viz/tessellator.py` & `viz/inspector.py` (GUI Phase 1)** — Local FastAPI + Three.js 3D CAD Inspector with native STEP/XCAF colors, crisp B-Rep crease edges, 3D reference triad, tap-driven assembly/part/face tree sync, live `FaceDescriptor` inspection, debug overlays (normals, convexity, dihedrals), and multi-face `Copy Face IDs`.

---

## Evaluation: Before → After (Completed Stages)

End-to-end matching benchmarks against hand-labelled golden JSONs (Scenarios 1–4 + full-assembly stress test) will be added once Modules 3–7 are complete. Below is what Modules 1, 2, and GUI Phase 1 have solved so far, verified by `uv run pytest`:

| Capability | Before (Raw STEP / Naive Ingestion) | After (`cad-automate-brep` Today) | Verified By |
|---|---|---|---|
| **Split analytical faces** | A single bore or face exported as two 180° half-cylinders breaks face-count & group matching | Merged into **1 deterministic logical face** via `ShapeUpgrade_UnifySameDomain` with origin mapping | `test_split_bore_unifies_to_single_logical_face` |
| **Assembly hierarchy & IDs** | Plain STEP readers flatten compounds; duplicate part names collide | Full XCAF tree preserved with unique path `part_id`, native colors, and flat-compound fallback | `test_load_xcaf_assembly_tree_and_prototype_reuse`, `test_flat_multi_solid_compound_splits_into_parts` |
| **Surface orientation & convexity** | Raw UV normals can point inward; cylinder axes have arbitrary signs | Outward normals honor `TopAbs_REVERSED`; axes are sign-canonicalized; peg (`convex`) vs. bore (`concave`) and edge dihedrals (`convex`/`concave`/`smooth`) extracted | `test_extractor.py` (8 tests) |
| **Repeated parts & reloads** | Identical prototypes re-processed on every instance and every run | Prototypes unified & extracted once per unique shape + SHA-256 disk cache (`outputs/.cache/`) | `test_prototype_reuse_and_disk_cache` |
| **Visual QA & face selection** | Picking face IDs and checking normals blindly from terminal dumps | Interactive 3D CAD Inspector with native XCAF colors, normal/convexity/dihedral overlays, tree sync, and `Copy Face IDs` | `test_inspector.py` (2 tests) |

---

## Key Decisions & Next Steps

### Engineering Decisions Made
1. **Deterministic B-Rep math over ML/point clouds:** Uses exact analytical surface parameters from OpenCASCADE (`cadquery-ocp`) and rigid $SE(3)$ math in NumPy—no training data, no stochastic variance, and exact sub-millimeter gap classification.
2. **OCP / Pure-NumPy layering:** Isolating OpenCASCADE to `loader`, `extractor`, `verify`, and `reporter` keeps core matching logic fast, readable, and testable with plain `FaceDescriptor` objects.
3. **Prototype reuse + disk caching:** Large assemblies reuse repeated fasteners/sub-parts; unifying and extracting each prototype once (plus hashing source STEP files to `outputs/.cache/`) avoids redundant kernel work.
4. **GUI Phase 1 before matching:** Shipping the 3D Inspector immediately after Module 2 made it possible to catch real STEP rendering, face-stitching, and orientation edge cases visually before building the matcher on top of them.

### Next 3 Things to Build / Improve
1. **Planes-only vertical slice (Modules 3 → 6 + Module 0 fixtures):** Implement `tests/generate_fixtures.py` and wire `signature.py` → `matcher.py` → `alignment.py` (with `det(R) = +1` mirror guard) → `verify.py` → `dedup.py` end-to-end on planar fixtures (`f0`, `f2`) before widening to cylinders (`f1`), multi-part mates (`f4`), cones, and tori.
2. **CLI & GUI Phase 2 (`match`, `list-faces`, interactive mating):** Connect Modules 3–6 into `viz/inspector.py` and `cli.py` so users can select query faces directly in the 3D viewport, run matching, and inspect highlighted match instances, fit classes, free DOFs, and signed gaps.
3. **Golden-file evaluation suite & real-assembly stress testing:** Create hand-labelled `tests/golden/*.json` expectations for the 4 real-CAD scenarios (chuck + key, bench vice, multi-part shaft/hub key, pulley on shaft) and profile full `WM290V_RedrawStart.stp` runs against the `< 60 s` warm-cache budget.

---

## Cost & Speed

- **API / Inference Cost:** **$0.00 per 1,000 runs.** The entire pipeline runs locally on CPU with OpenCASCADE and NumPy—there are zero LLM calls, paid APIs, or GPU requirements. *(Per-1,000-run dollar pricing is only relevant to hosted/LLM pipelines and does not apply here.)*
- **Current Speed:** The full automated test suite (`26` unit & integration tests covering XCAF STEP write/load, face unification, feature extraction, caching, tessellation, and FastAPI endpoints) completes in **~3.7 s** on Windows.
- **Target Speed (Full Pipeline):** `< 60 s` on full real-world assemblies (e.g., `WM290V_RedrawStart.stp`) with a warm SHA-256 feature cache.

---

## Limits (What This Engine Must Never Do)

- **Never match mirror images:** Rigid alignment must enforce $\det(R) = +1$ so a left-hand part never matches a right-hand slot.
- **Never compare raw world normals before $SE(3)$ alignment:** Matching must remain completely pose-invariant.
- **Never ignore B-Rep face orientation (`TopAbs_REVERSED`):** Outward normals and convexity must always account for topological face orientation.
- **Never conflate fit class with kinematic DOFs:** Fit (`interference_fit`, `exact_fit`, `clearance_fit`) is determined strictly by aligned signed surface gap; free DOFs (`rigid`, `prismatic`, `revolute`, `cylindrical`, `planar`) are determined strictly by geometry.
- **Never key part identity on CAD display names:** Always identify instances by their unique assembly tree path (`part_id`), and deduplicate symmetric permutations by `frozenset((part_id, face_id))` while preserving distinct physical instances (including multi-part matches).
- **Never silently match unsupported freeform/deformable geometry:** Freeform B-splines are classified `"other"`, skipped, and reported as warnings; deformable parts (belts, springs, seals) and full dynamic simulation are out of scope for v1.

---

## Quick Start (Windows / `uv`)

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Install dependencies into the project .venv
uv sync

# 2. Run the test suite
uv run pytest

# 3. Launch the Interactive 3D CAD Inspector
uv run cad-inspector
# Or open a specific STEP file directly:
uv run python -m cad_automate.viz.inspector --file path\to\assembly.step
```
