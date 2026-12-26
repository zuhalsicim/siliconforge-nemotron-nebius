from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .kernel_analyzer import KERNEL_PRESETS
from .nemotron_pipeline import (
    NEBIUS_BASE_URL,
    NEMOTRON_NANO_MODEL,
    NEMOTRON_SUPER_MODEL,
    NEMOTRON_VL_MODEL,
    OptimizeKernelRequest,
    run_nemotron_optimization,
)
from .roofline import GPU_CATALOG

app = FastAPI(
    title="SiliconForge Nemotron — NVIDIA GPU Kernel & Roofline Optimizer",
    description="Nebius AI Builder Hackathon (Best Use of NVIDIA): Multi-model NVIDIA Nemotron-3 pipeline on Nebius Token Factory + Tavily grounding + SVG Roofline Profiler.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "nebius_base_url": NEBIUS_BASE_URL,
        "nemotron_models": [NEMOTRON_SUPER_MODEL, NEMOTRON_NANO_MODEL, NEMOTRON_VL_MODEL],
        "gpus": len(GPU_CATALOG),
        "presets": len(KERNEL_PRESETS),
    }


@app.get("/api/catalog")
async def catalog() -> dict[str, Any]:
    return {
        "gpus": [asdict(g) for g in GPU_CATALOG.values()],
        "presets": [
            {"id": p.id, "title": p.title, "language": p.language, "naive_code": p.naive_code}
            for p in KERNEL_PRESETS.values()
        ],
        "models": [
            {"id": NEMOTRON_SUPER_MODEL, "role": "Deep Kernel Synthesis (120B MoE)"},
            {"id": NEMOTRON_NANO_MODEL, "role": "Fast Bottleneck Triage (30B MoE)"},
            {"id": NEMOTRON_VL_MODEL, "role": "Multimodal Roofline / Profiler Vision"},
        ],
    }


@app.post("/api/optimize")
async def optimize(req: OptimizeKernelRequest) -> dict[str, Any]:
    return await run_nemotron_optimization(req)


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=_FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str) -> FileResponse:
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_FRONTEND_DIST / "index.html")
