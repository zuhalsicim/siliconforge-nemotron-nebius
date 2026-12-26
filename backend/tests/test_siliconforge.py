from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.roofline import compute_roofline

client = TestClient(app)


def test_health_and_catalog() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "api.tokenfactory.nebius.com" in r.json()["nebius_base_url"]

    c = client.get("/api/catalog")
    assert c.status_code == 200
    assert len(c.json()["gpus"]) == 5
    assert len(c.json()["presets"]) == 3


def test_roofline_physics_blackwell_b200() -> None:
    low_ai = compute_roofline("nvidia-b200", flops=1e11, bytes_moved=1e11, precision="bf16")
    assert low_ai["bottleneck"] == "MEMORY_BOUND"
    assert low_ai["ridge_point"] > 200.0

    high_ai = compute_roofline("nvidia-b200", flops=5e14, bytes_moved=1e11, precision="bf16")
    assert high_ai["bottleneck"] == "COMPUTE_BOUND"
    assert high_ai["achieved_tflops"] > 1000.0


def test_all_kernel_presets_optimize_with_positive_speedup() -> None:
    for pid in ("naive-gemm-triton", "fused-online-softmax", "fused-rmsnorm-residual"):
        r = client.post("/api/optimize", json={"preset_id": pid, "gpu_id": "nvidia-b200"})
        assert r.status_code == 200
        d = r.json()
        assert d["predicted_speedup_x"] > 2.0
        assert len(d["bottlenecks_detected"]) >= 1
        assert "optimized_nemotron_kernel" in d["unified_diff"]
        assert d["roofline_after"]["achieved_tflops"] > d["roofline_before"]["achieved_tflops"]
