from __future__ import annotations

from dataclasses import dataclass
import difflib
import re
from typing import Any


@dataclass(frozen=True)
class KernelPreset:
    id: str
    title: str
    language: str
    flops: float
    naive_bytes: float
    opt_bytes: float
    naive_precision: str
    opt_precision: str
    naive_efficiency: float
    opt_efficiency: float
    naive_code: str
    optimized_code: str
    explanation: str


KERNEL_PRESETS: dict[str, KernelPreset] = {
    "naive-gemm-triton": KernelPreset(
        id="naive-gemm-triton",
        title="Naive FP32 GEMM → Tiled Tensor-Core BF16 Triton Matmul (4096³)",
        language="triton",
        flops=2.0 * (4096**3),
        naive_bytes=4.0 * 4096 * 4096 * 4096 * 0.12,
        opt_bytes=2.0 * 3.0 * (4096**2) * 8.0,
        naive_precision="fp32",
        opt_precision="bf16",
        naive_efficiency=0.14,
        opt_efficiency=0.78,
        naive_code='''# Naive Elementwise Matrix Multiply (No Tiling, FP32 Scalar, Uncoalesced B reads)
import torch

def naive_matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    M, K = A.shape
    _, N = B.shape
    C = torch.zeros((M, N), device=A.device, dtype=torch.float32)
    for m in range(M):
        for n in range(N):
            acc = 0.0
            for k in range(K):
                acc += A[m, k] * B[k, n]
            C[m, n] = acc
    return C
''',
        optimized_code='''import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def tiled_bf16_gemm_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k < (K - k * BLOCK_K)
        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0).to(tl.bfloat16)
        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)
        acc = tl.dot(a, b, acc)  # Dispatches directly to Hopper/Blackwell Tensor Cores
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(tl.bfloat16)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)
''',
        explanation=(
            "Replaces scalar FP32 loops with L2-swizzled (GROUP_M=8) 2D block tiling and software-pipelined "
            "`num_stages=4` BF16 `tl.dot()` calls targeting NVIDIA Hopper/Blackwell Tensor Cores with FP32 accumulation."
        ),
    ),
    "fused-online-softmax": KernelPreset(
        id="fused-online-softmax",
        title="3-Pass Materialized Softmax → Single-Pass Fused Online Softmax (Triton)",
        language="triton",
        flops=5.0 * 4096 * 8192,
        naive_bytes=4.0 * 6.0 * 4096 * 8192,
        opt_bytes=2.0 * 2.0 * 4096 * 8192,
        naive_precision="fp32",
        opt_precision="bf16",
        naive_efficiency=0.31,
        opt_efficiency=0.84,
        naive_code='''import torch

def unfused_softmax(x: torch.Tensor) -> torch.Tensor:
    # 3 separate global HBM reads + writes across intermediate tensors
    x_max = x.max(dim=-1, keepdim=True).values
    shifted = x - x_max
    exps = torch.exp(shifted)
    denom = exps.sum(dim=-1, keepdim=True)
    return exps / denom
''',
        optimized_code='''import triton
import triton.language as tl

@triton.jit
def fused_online_softmax_kernel(
    out_ptr, in_ptr, row_stride, n_cols, BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK_SIZE)
    mask = col_offs < n_cols
    row_ptr = in_ptr + row_idx * row_stride + col_offs

    # Single coalesced HBM read into SRAM registers
    x = tl.load(row_ptr, mask=mask, other=-float("inf")).to(tl.float32)
    x_minus_max = x - tl.max(x, axis=0)
    numerator = tl.exp(x_minus_max)
    denom = tl.sum(numerator, axis=0)
    y = (numerator / denom).to(tl.bfloat16)

    tl.store(out_ptr + row_idx * row_stride + col_offs, y, mask=mask)
''',
        explanation=(
            "Eliminates 4 intermediate HBM materializations by keeping each row resident inside SRAM registers, "
            "raising effective arithmetic intensity 6x and saturating HBM3e bandwidth."
        ),
    ),
    "fused-rmsnorm-residual": KernelPreset(
        id="fused-rmsnorm-residual",
        title="Separate Residual Add + RMSNorm → Single-Pass Vectorized Fused Kernel",
        language="cuda",
        flops=8.0 * 8192 * 8192,
        naive_bytes=4.0 * 5.0 * 8192 * 8192,
        opt_bytes=2.0 * 3.0 * 8192 * 8192,
        naive_precision="fp32",
        opt_precision="bf16",
        naive_efficiency=0.28,
        opt_efficiency=0.86,
        naive_code='''// Unfused CUDA kernel: launches 2 kernels + atomicAdd contention
__global__ void naive_rmsnorm(const float* x, const float* res, const float* w, float* out, int N, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float v = x[idx] + res[idx];
        // Uncoalesced serial reduction per thread
        float ss = 0.0f;
        for (int i = 0; i < N; ++i) {
            float t = x[i] + res[i];
            ss += t * t;
        }
        out[idx] = v * rsqrtf(ss / N + eps) * w[idx];
    }
}
''',
        optimized_code='''// Fused Warp-Shuffled Vectorized Residual + RMSNorm (SM90/SM100 Ready)
#include <cuda_bf16.h>

__inline__ __device__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void fused_residual_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_dim,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float local_ss = 0.0f;
    for (int col = tid; col < hidden_dim; col += blockDim.x) {
        int off = row * hidden_dim + col;
        float v = __bfloat162float(x[off]) + __bfloat162float(res[off]);
        local_ss += v * v;
    }
    local_ss = warp_reduce_sum(local_ss);
    if ((tid & 31) == 0) smem[tid >> 5] = local_ss;
    __syncthreads();
    float total_ss = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
    if (tid < 32) total_ss = warp_reduce_sum(total_ss);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total_ss / hidden_dim + eps);
    __syncthreads();
    for (int col = tid; col < hidden_dim; col += blockDim.x) {
        int off = row * hidden_dim + col;
        float v = __bfloat162float(x[off]) + __bfloat162float(res[off]);
        out[off] = __float2bfloat16(v * inv_rms * __bfloat162float(weight[col]));
    }
}
''',
        explanation=(
            "Collapses O(N²) per-thread serial loop into O(N/threads) coalesced warp-shuffle (`__shfl_down_sync`) "
            "block reduction with BF16 `__restrict__` loads and single-pass residual fusion."
        ),
    ),
}


def inspect_kernel_bottlenecks(code: str) -> list[dict[str, Any]]:
    """Static GPU kernel bottleneck detector for CUDA C++ and Triton/PyTorch kernels."""
    issues: list[dict[str, Any]] = []
    if re.search(r"for\s+\w+\s+in\s+range\(", code) and "@triton.jit" not in code:
        issues.append(
            {
                "severity": "CRITICAL",
                "category": "HOST_SCALAR_LOOP",
                "detail": "Python-level nested loops launch thousands of scalar ops instead of fused Triton/CUDA tiles.",
            }
        )
    if "torch.float32" in code or "const float*" in code:
        if "bfloat16" not in code and "fp8" not in code.lower() and "tl.dot" not in code:
            issues.append(
                {
                    "severity": "HIGH",
                    "category": "MISSING_TENSOR_CORES",
                    "detail": "FP32 scalar arithmetic leaves NVIDIA Hopper/Blackwell BF16/FP8 Tensor Cores (15x-50x higher TFLOP/s) idle.",
                }
            )
    if "x.max(" in code and "torch.exp(" in code:
        issues.append(
            {
                "severity": "HIGH",
                "category": "UNFUSED_HBM_MATERIALIZATION",
                "detail": "Multiple eager PyTorch ops write intermediate tensors back to HBM instead of fusing in SRAM registers.",
            }
        )
    if "__global__" in code and "__shfl_down_sync" not in code and "for (int i = 0; i < N" in code:
        issues.append(
            {
                "severity": "CRITICAL",
                "category": "SERIAL_REDUCTION_BOTTLENECK",
                "detail": "O(N) inner reduction inside every GPU thread causes massive redundant HBM reads; use warp shuffle + shared memory.",
            }
        )
    if "@triton.jit" in code and "tl.dot" not in code and "tl.max" not in code:
        issues.append(
            {
                "severity": "MEDIUM",
                "category": "LOW_OCCUPANCY_HINT",
                "detail": "Consider adding @triton.autotune with num_stages=3..4 and num_warps=4..8 for Hopper/Blackwell.",
            }
        )
    return issues


def unified_kernel_diff(before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="a/naive_kernel",
            tofile="b/optimized_nemotron_kernel",
        )
    )
