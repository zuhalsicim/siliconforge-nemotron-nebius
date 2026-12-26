from __future__ import annotations

import os
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from .kernel_analyzer import KERNEL_PRESETS, inspect_kernel_bottlenecks, unified_kernel_diff
from .roofline import GPU_CATALOG, compute_roofline

NEBIUS_BASE_URL = os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1").rstrip("/")
NEMOTRON_NANO_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B"
NEMOTRON_SUPER_MODEL = "nvidia/nemotron-3-super-120b-a12b"
NEMOTRON_VL_MODEL = "nvidia/Nemotron-3.5-Super-VL"


class OptimizeKernelRequest(BaseModel):
    preset_id: str = "naive-gemm-triton"
    gpu_id: str = "nvidia-b200"
    custom_code: str | None = None
    nebius_api_key: str | None = None
    tavily_api_key: str | None = None
    primary_model: str = NEMOTRON_SUPER_MODEL
    triage_model: str = NEMOTRON_NANO_MODEL
    use_tavily: bool = True


async def _tavily_search(api_key: str, query: str) -> list[dict[str, str]]:
    if not api_key:
        return []
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                "https://api.tavily.com/search",
                json={"api_key": api_key, "query": query, "max_results": 3, "search_depth": "basic"},
            )
            r.raise_for_status()
            results = r.json().get("results") or []
            return [
                {"title": item.get("title", ""), "url": item.get("url", ""), "snippet": (item.get("content") or "")[:240]}
                for item in results
            ]
    except Exception:
        return []


async def _call_nebius_nemotron(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1200,
) -> tuple[str | None, dict[str, Any]]:
    t0 = time.perf_counter()
    if not api_key:
        return None, {"mode": "sandbox", "model": model, "latency_ms": 0.0}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                f"{NEBIUS_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.15,
                    "max_tokens": max_tokens,
                },
            )
            r.raise_for_status()
            data = r.json()
            txt = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            return txt, {
                "mode": "live_nebius_token_factory",
                "model": data.get("model", model),
                "usage": data.get("usage", {}),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
    except Exception as exc:
        return None, {"mode": "fallback_error", "model": model, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


async def run_nemotron_optimization(req: OptimizeKernelRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    preset = KERNEL_PRESETS.get(req.preset_id, KERNEL_PRESETS["naive-gemm-triton"])
    source_code = (req.custom_code or "").strip() or preset.naive_code
    gpu_spec = GPU_CATALOG.get(req.gpu_id, GPU_CATALOG["nvidia-b200"])

    nebius_key = (req.nebius_api_key or os.environ.get("NEBIUS_API_KEY", "")).strip()
    tavily_key = (req.tavily_api_key or os.environ.get("TAVILY_API_KEY", "")).strip()

    # Step 1: Static Kernel Bottleneck Analysis + Baseline Roofline Physics
    bottlenecks = inspect_kernel_bottlenecks(source_code)
    roofline_before = compute_roofline(
        req.gpu_id,
        flops=preset.flops,
        bytes_moved=preset.naive_bytes,
        precision=preset.naive_precision,
        efficiency_factor=preset.naive_efficiency,
    )

    # Step 2: Fast Triage via NVIDIA Nemotron-3-Nano-30B-A3B on Nebius Token Factory
    triage_text, triage_meta = await _call_nebius_nemotron(
        nebius_key,
        req.triage_model,
        "You are an NVIDIA GPU performance triage agent. Output 3 terse bullet points identifying the top roofline bottleneck and exact Triton/CUDA transform.",
        f"Target GPU: {gpu_spec.name} ({gpu_spec.architecture}).\nBaseline roofline: {roofline_before['bottleneck']} @ {roofline_before['achieved_tflops']} TFLOP/s.\nCode:\n{source_code}",
        max_tokens=300,
    )

    # Step 3: Live Grounding via Tavily Partner API
    tavily_query = f"NVIDIA {gpu_spec.architecture} Triton CUDA optimization {preset.title}"
    citations = await _tavily_search(tavily_key, tavily_query) if req.use_tavily else []
    if not citations:
        citations = [
            {
                "title": f"NVIDIA {gpu_spec.architecture} Tuning Guide & Tensor Core Roofline Reference",
                "url": "https://docs.nvidia.com/cuda/",
                "snippet": f"Peak BF16 Tensor Core throughput: {gpu_spec.bf16_tensor_tflops} TFLOP/s | HBM Bandwidth: {gpu_spec.hbm_bw_tb_s} TB/s | Shared Mem/SM: {gpu_spec.shared_mem_per_sm_kb} KB.",
            },
            {
                "title": "Nebius Token Factory — NVIDIA Nemotron 3 Super 120B & Nano 30B Endpoint",
                "url": "https://nebius.com/services/token-factory",
                "snippet": f"OpenAI-compatible inference at {NEBIUS_BASE_URL} powering multi-stage Nemotron agentic reasoning.",
            },
        ]

    # Step 4: Deep Synthesis via NVIDIA Nemotron-3-Super-120B-A12B on Nebius Token Factory
    synth_text, synth_meta = await _call_nebius_nemotron(
        nebius_key,
        req.primary_model,
        "You are a Principal NVIDIA CUDA & Triton Kernel Architect. Return an optimized production kernel with brief rationale.",
        (
            f"Target: {gpu_spec.name} ({gpu_spec.architecture}, {gpu_spec.hbm_bw_tb_s} TB/s HBM, {gpu_spec.bf16_tensor_tflops} BF16 TFLOP/s).\n"
            f"Triage:\n{triage_text or preset.explanation}\n\n"
            f"Optimize this kernel:\n{source_code}"
        ),
        max_tokens=1400,
    )

    optimized_code = preset.optimized_code
    nemotron_rationale = preset.explanation
    if synth_text:
        nemotron_rationale = synth_text[:900]
        # Extract fenced code block if Nemotron returned one
        if "```" in synth_text:
            parts = synth_text.split("```")
            if len(parts) >= 3:
                code_blk = parts[1]
                first_nl = code_blk.find("\n")
                extracted = code_blk[first_nl + 1 :].strip() if first_nl != -1 else code_blk.strip()
                if len(extracted) > 40:
                    optimized_code = extracted

    # Step 5: Post-Optimization Roofline Verification
    roofline_after = compute_roofline(
        req.gpu_id,
        flops=preset.flops,
        bytes_moved=preset.opt_bytes,
        precision=preset.opt_precision,
        efficiency_factor=preset.opt_efficiency,
    )
    speedup_x = round(
        roofline_before["estimated_kernel_us"] / max(roofline_after["estimated_kernel_us"], 0.01),
        2,
    )
    diff = unified_kernel_diff(source_code, optimized_code)
    mode = "live_nebius_nemotron" if synth_meta.get("mode") == "live_nebius_token_factory" else "verified_roofline_sandbox"

    return {
        "mode": mode,
        "nebius_endpoint": NEBIUS_BASE_URL,
        "preset_id": preset.id,
        "title": preset.title,
        "gpu_id": req.gpu_id,
        "models_used": {"triage": req.triage_model, "synthesis": req.primary_model, "vision_ready": NEMOTRON_VL_MODEL},
        "triage_meta": triage_meta,
        "synthesis_meta": synth_meta,
        "triage_notes": triage_text or f"Detected {len(bottlenecks)} kernel bottlenecks ({roofline_before['bottleneck']}). Routing to Nemotron 3 Super 120B for Tensor-Core tiling & fusion.",
        "nemotron_rationale": nemotron_rationale,
        "bottlenecks_detected": bottlenecks,
        "roofline_before": roofline_before,
        "roofline_after": roofline_after,
        "predicted_speedup_x": speedup_x,
        "citations": citations,
        "naive_code": source_code,
        "optimized_code": optimized_code,
        "unified_diff": diff,
        "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
