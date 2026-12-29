# AGENTS.md — CAD Auto-Mating Engine

## 1. Project Context
Deterministic, pose-invariant B-Rep auto-mating engine.
Input: Single-part STEP + selected face IDs + target assembly STEP.
Output: All matching face groups across all instances (classified as exact/interference vs. sliding/clearance), JSON report, and highlighted renders.

## 2. Environment & Commands (Windows)
- Package manager: `uv` (Python 3.12, `.venv/`). Never install into Conda base.
- CAD kernel: `cadquery-ocp` (OpenCASCADE). Do not switch to `pythonocc-core` or ML/PyTorch.
- Run Python: `uv run python <script.py>`
- Run tests: `uv run pytest`
- Terminal: User runs Windows `cmd.exe` or PowerShell (never suggest Unix-only commands like `cat << EOF`).

## 3. Architectural & Geometry Rules
- Strictly modular pipeline: `loader` -> `features` -> `signature` -> `matcher` -> `alignment` -> `dedup` -> `reporter`.
- Never compare raw world normals before $SE(3)$ rigid alignment.
- Always check B-Rep face orientation (`TopAbs_REVERSED`) when computing outward normals and convexity.
- Exact vs. sliding/clearance fit is determined by aligned surface gap, NOT parallel vs. opposite normals.
- Deduplicate symmetric rotations by `frozenset((part_id, face_id) for each contact)` while preserving all distinct physical instances. A single match may span multiple target parts.

## 4. Coding & Verification Standards
- Work on ONLY ONE module per task. Do not modify unrelated modules.
- Define explicit input/output schemas using `pydantic` or `dataclasses`.
- Every module must ship with a `pytest` unit test using synthetic STEP fixtures.
- Never claim code works without running `uv run pytest`.

## 5. Communication Style
- The user is a mechanical engineer learning software architecture.
- Before editing code, state the 3-step plan.
- Briefly explain any non-obvious OpenCASCADE (`OCP`) API calls in geometric terms.