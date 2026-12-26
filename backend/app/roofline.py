from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GpuSpec:
    id: str
    name: str
    architecture: str
    vram_gb: float
    hbm_bw_tb_s: float
    fp32_tflops: float
    bf16_tensor_tflops: float
    fp8_tensor_tflops: float
    sm_count: int
    shared_mem_per_sm_kb: int
    nebius_available: bool


GPU_CATALOG: dict[str, GpuSpec] = {
    "nvidia-b200": GpuSpec(
        id="nvidia-b200",
        name="NVIDIA HGX B200 (180 GB HBM3e)",
        architecture="Blackwell (SM100)",
        vram_gb=180.0,
        hbm_bw_tb_s=8.0,
        fp32_tflops=80.0,
        bf16_tensor_tflops=2250.0,
        fp8_tensor_tflops=4500.0,
        sm_count=160,
        shared_mem_per_sm_kb=256,
        nebius_available=True,
    ),
    "nvidia-h200": GpuSpec(
        id="nvidia-h200",
        name="NVIDIA H200 SXM (141 GB HBM3e)",
        architecture="Hopper (SM90)",
        vram_gb=141.0,
        hbm_bw_tb_s=4.8,
        fp32_tflops=67.0,
        bf16_tensor_tflops=989.0,
        fp8_tensor_tflops=1979.0,
        sm_count=132,
        shared_mem_per_sm_kb=228,
        nebius_available=True,
    ),
    "nvidia-h100": GpuSpec(
        id="nvidia-h100",
        name="NVIDIA H100 SXM5 (80 GB HBM3)",
        architecture="Hopper (SM90)",
        vram_gb=80.0,
        hbm_bw_tb_s=3.35,
        fp32_tflops=67.0,
        bf16_tensor_tflops=989.0,
        fp8_tensor_tflops=1979.0,
        sm_count=132,
        shared_mem_per_sm_kb=228,
        nebius_available=True,
    ),
    "nvidia-rtx5090": GpuSpec(
        id="nvidia-rtx5090",
        name="NVIDIA GeForce RTX 5090 (32 GB GDDR7)",
        architecture="Blackwell (SM120)",
        vram_gb=32.0,
        hbm_bw_tb_s=1.792,
        fp32_tflops=104.8,
        bf16_tensor_tflops=419.0,
        fp8_tensor_tflops=838.0,
        sm_count=170,
        shared_mem_per_sm_kb=128,
        nebius_available=False,
    ),
    "nvidia-l40s": GpuSpec(
        id="nvidia-l40s",
        name="NVIDIA L40S (48 GB GDDR6)",
        architecture="Ada Lovelace (SM89)",
        vram_gb=48.0,
        hbm_bw_tb_s=0.864,
        fp32_tflops=91.6,
        bf16_tensor_tflops=362.0,
        fp8_tensor_tflops=733.0,
        sm_count=142,
        shared_mem_per_sm_kb=100,
        nebius_available=True,
    ),
}


def compute_roofline(
    gpu_id: str,
    flops: float,
    bytes_moved: float,
    precision: str = "bf16",
    efficiency_factor: float = 0.72,
) -> dict[str, Any]:
    """Compute exact roofline model coordinates, ridge point, bottleneck, and achievable TFLOP/s."""
    spec = GPU_CATALOG.get(gpu_id, GPU_CATALOG["nvidia-h200"])
    peak_tflops = {
        "fp32": spec.fp32_tflops,
        "bf16": spec.bf16_tensor_tflops,
        "fp8": spec.fp8_tensor_tflops,
    }.get(precision.lower(), spec.bf16_tensor_tflops)

    ai = flops / max(bytes_moved, 1.0)  # FLOPs / Byte
    ridge_point = peak_tflops / max(spec.hbm_bw_tb_s, 0.001)  # FLOPs / Byte
    mem_ceiling_tflops = ai * spec.hbm_bw_tb_s
    roof_tflops = min(peak_tflops, mem_ceiling_tflops)
    achieved_tflops = round(roof_tflops * efficiency_factor, 2)
    bottleneck = "MEMORY_BOUND" if ai < ridge_point else "COMPUTE_BOUND"
    est_time_us = round((flops / max(achieved_tflops * 1e12, 1.0)) * 1e6, 2)

    return {
        "gpu": asdict(spec),
        "precision": precision.lower(),
        "arithmetic_intensity": round(ai, 2),
        "ridge_point": round(ridge_point, 2),
        "peak_tflops": peak_tflops,
        "roof_tflops": round(roof_tflops, 2),
        "achieved_tflops": achieved_tflops,
        "utilization_pct": round((achieved_tflops / max(peak_tflops, 0.01)) * 100.0, 2),
        "bottleneck": bottleneck,
        "estimated_kernel_us": est_time_us,
    }
