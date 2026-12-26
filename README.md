# 🟢⚡ SiliconForge — NVIDIA Nemotron GPU Kernel & Roofline Optimizer

> **Nebius AI Builder Hackathon Submission (Targeting $5,000 *Best Use of NVIDIA* + $20k/$15k/$10k Grand Prizes + Tavily Partner Award)**  
> **Live Production Demo**: https://siliconforge-nemotron.sicimzuhal.workers.dev  
> A multi-stage agentic GPU kernel optimization workbench powered natively by **NVIDIA Nemotron-3 MoE models on Nebius Token Factory (`https://api.tokenfactory.nebius.com/v1/`)**, grounded via **Tavily Search**, and verified with an interactive **Log-Log Hardware Roofline Physics Engine** covering NVIDIA HGX B200, H200 SXM, H100 SXM5, L40S, and GeForce RTX 5090.

![SiliconForge Nemotron Live UI](docs/screenshot.png)

## Multi-Model NVIDIA Nemotron Architecture
1. **Static CUDA/Triton Bottleneck Detector** (`kernel_analyzer.py`): Identifies scalar host loops, idle Tensor Cores, unfused HBM materialization, and serial thread reductions.
2. **Stage 1 Triage (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`)**: Low-latency bottleneck classification via Nebius Token Factory.
3. **Stage 2 Grounding (`Tavily Partner API`)**: Retrieves live NVIDIA Hopper/Blackwell & Triton optimization specs.
4. **Stage 3 Kernel Rewrite (`nvidia/nemotron-3-super-120b-a12b`)**: Synthesizes L2-swizzled Tensor-Core BF16 Triton GEMMs, fused online softmax, and warp-shuffled CUDA RMSNorm kernels.
5. **Stage 4 Roofline Physics Plotter (`roofline.py` + `RooflineSvg.tsx`)**: Computes exact arithmetic intensity (`FLOPs/Byte`), ridge point, achieved TFLOP/s, and predicted speedup factor (`Before` → `After`).

## Quickstart
```bash
cd backend
pip install -r requirements.txt
pytest -v
set NEBIUS_API_KEY=your_free_builder_key
set TAVILY_API_KEY=your_free_tavily_key
python -m uvicorn app.main:app --host 127.0.0.1 --port 8767
```
Open **`http://127.0.0.1:8767`**.
