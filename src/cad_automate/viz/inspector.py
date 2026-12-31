"""Interactive CAD Inspector FastAPI server.

Launch via::

    uv run python -m cad_automate.viz.inspector
    uv run python -m cad_automate.viz.inspector --file Test-Cad/Lathe-wm290/WM290V_RedrawStart.stp
"""

from __future__ import annotations

import argparse
import tempfile
import time
import webbrowser
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cad_automate.features.extractor import extract_assembly_features
from cad_automate.loading.loader import load_assemblies, load_assembly
from cad_automate.viz.tessellator import tessellate_assembly

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STEP_EXTS = {".step", ".stp", ".STEP", ".STP"}


class LoadPathRequest(BaseModel):
    paths: list[str]
    unify_faces: bool = True


def _find_workspace_step_files(workspace_root: Path) -> list[dict[str, Any]]:
    """Discover .step/.stp files under the workspace (excluding .venv/.git)."""
    results: list[dict[str, Any]] = []
    if not workspace_root.is_dir():
        return results

    skip_dirs = {".venv", ".git", "__pycache__", ".pytest_cache", "node_modules"}
    for path in sorted(workspace_root.rglob("*")):
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.is_file() and path.suffix in _STEP_EXTS:
            rel = path.relative_to(workspace_root).as_posix()
            results.append(
                {
                    "name": path.name,
                    "rel_path": rel,
                    "abs_path": str(path.resolve()),
                    "size_kb": round(path.stat().st_size / 1024.0, 1),
                }
            )
    return results


def _load_and_build_scene(
    step_paths: list[Path],
    *,
    unify_faces: bool,
    cache_dir: Path | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if len(step_paths) == 1:
        loaded = load_assembly(step_paths[0], unify_faces=unify_faces)
    else:
        loaded = load_assemblies(step_paths, unify_faces=unify_faces)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    extraction = extract_assembly_features(
        loaded.parts,
        cache_source_paths=loaded.source_paths if unify_faces else None,
        cache_dir=cache_dir if unify_faces else None,
    )
    t_extract = time.perf_counter() - t1

    t2 = time.perf_counter()
    payload = tessellate_assembly(loaded, extraction)
    t_tess = time.perf_counter() - t2

    payload["timings_s"] = {
        "load": round(t_load, 3),
        "extract": round(t_extract, 3),
        "tessellate": round(t_tess, 3),
        "total": round(t_load + t_extract + t_tess, 3),
    }
    return payload


def create_app(
    *,
    workspace_root: Path | None = None,
    cache_dir: Path | None = None,
    initial_file: Path | None = None,
) -> FastAPI:
    """Create the FastAPI app for the Interactive CAD Inspector."""
    root = (workspace_root or Path.cwd()).resolve()
    resolved_cache = cache_dir if cache_dir is not None else (root / "outputs" / ".cache")

    app = FastAPI(title="CAD Auto-Mating Inspector", version="0.1.0")
    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(_STATIC_DIR / "index.html"))

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            "workspace_root": str(root),
            "initial_file": str(initial_file.resolve()) if initial_file else None,
        }

    @app.get("/api/workspace-files")
    def list_workspace_files() -> dict[str, Any]:
        return {"files": _find_workspace_step_files(root)}

    @app.post("/api/load-path")
    def load_from_path(req: LoadPathRequest) -> dict[str, Any]:
        if not req.paths:
            raise HTTPException(status_code=400, detail="No STEP paths provided")
        resolved: list[Path] = []
        for raw in req.paths:
            p = Path(raw)
            if not p.is_absolute():
                p = (root / p).resolve()
            if not p.is_file():
                raise HTTPException(status_code=404, detail=f"File not found: {raw}")
            resolved.append(p)
        try:
            return _load_and_build_scene(
                resolved, unify_faces=req.unify_faces, cache_dir=resolved_cache
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/load-upload")
    async def load_from_upload(
        files: list[UploadFile] = File(...),
        unify_faces: bool = Form(True),
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No STEP files uploaded")
        with tempfile.TemporaryDirectory(prefix="cad_inspector_") as tmp:
            tmp_paths: list[Path] = []
            for idx, uf in enumerate(files):
                fname = Path(uf.filename or f"upload_{idx}.step").name
                dest = Path(tmp) / f"{idx}_{fname}"
                dest.write_bytes(await uf.read())
                tmp_paths.append(dest)
            try:
                return _load_and_build_scene(
                    tmp_paths, unify_faces=unify_faces, cache_dir=None
                )
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Interactive CAD Inspector GUI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--file", type=Path, default=None, help="Optional STEP file to auto-load")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    import uvicorn

    app = create_app(initial_file=args.file)
    url = f"http://{args.host}:{args.port}"
    print(f"CAD Inspector running at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
