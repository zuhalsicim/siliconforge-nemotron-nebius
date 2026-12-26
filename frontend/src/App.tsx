import React, { useEffect, useState } from "react";
import { Cpu, ExternalLink, Flame, Play, Sparkles, Zap } from "lucide-react";
import { RooflineSvg } from "./components/RooflineSvg";

export default function App() {
  const [catalog, setCatalog] = useState<any>({ gpus: [], presets: [], models: [] });
  const [presetId, setPresetId] = useState("naive-gemm-triton");
  const [gpuId, setGpuId] = useState("nvidia-b200");
  const [nebiusKey, setNebiusKey] = useState("");
  const [tavilyKey, setTavilyKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<any>(null);

  useEffect(() => {
    fetch("/api/catalog").then((r) => r.json()).then(setCatalog).catch(() => {});
  }, []);

  const runOptimize = async () => {
    setBusy(true);
    try {
      const r = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset_id: presetId,
          gpu_id: gpuId,
          nebius_api_key: nebiusKey.trim() || null,
          tavily_api_key: tavilyKey.trim() || null,
          use_tavily: true,
        }),
      });
      setRes(await r.json());
    } finally {
      setBusy(false);
    }
  };

  const selectedPreset = catalog.presets?.find((p: any) => p.id === presetId);

  return (
    <div className="wrap">
      <header className="hdr">
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 42, height: 42, borderRadius: 11, background: "linear-gradient(135deg,#5c9300,#9be815)", display: "grid", placeItems: "center", color: "#051102" }}>
            <Cpu size={24} />
          </div>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 9, flexWrap: "wrap" }}>
              <h1 style={{ margin: 0, fontSize: 20 }}>SiliconForge · NVIDIA Nemotron Kernel &amp; Roofline Optimizer</h1>
              <span className="pill">Nebius AI Builder · Best Use of NVIDIA ($5,000+)</span>
            </div>
            <div style={{ fontSize: 12.5, color: "var(--muted)", marginTop: 3 }}>
              Multi-Stage <span className="mono">Nemotron-3-Nano-30B</span> → <span className="mono">Tavily Docs Grounding</span> → <span className="mono">Nemotron-3-Super-120B</span> via Nebius Token Factory
            </div>
          </div>
        </div>
      </header>

      <div className="grid">
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div>
            <label style={{ fontSize: 12, color: "var(--muted)", fontWeight: 700 }}>1. GPU Kernel Workload</label>
            <select className="select" style={{ marginTop: 6 }} value={presetId} onChange={(e) => setPresetId(e.target.value)}>
              {(catalog.presets || []).map((p: any) => (
                <option key={p.id} value={p.id}>{p.title}</option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ fontSize: 12, color: "var(--muted)", fontWeight: 700 }}>2. Target NVIDIA Silicon (Nebius AI Cloud &amp; Blackwell)</label>
            <select className="select" style={{ marginTop: 6 }} value={gpuId} onChange={(e) => setGpuId(e.target.value)}>
              {(catalog.gpus || []).map((g: any) => (
                <option key={g.id} value={g.id}>{g.name} — {g.bf16_tensor_tflops} BF16 TFLOP/s</option>
              ))}
            </select>
          </div>

          <div style={{ padding: 11, borderRadius: 10, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "var(--nv-bright)", marginBottom: 6 }}>
              Nebius Token Factory + Tavily Keys (Optional Live Mode)
            </div>
            <input className="input mono" type="password" placeholder="NEBIUS_API_KEY (or set env var)" value={nebiusKey} onChange={(e) => setNebiusKey(e.target.value)} />
            <input className="input mono" type="password" style={{ marginTop: 7 }} placeholder="TAVILY_API_KEY (for live NVIDIA docs grounding)" value={tavilyKey} onChange={(e) => setTavilyKey(e.target.value)} />
            <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 6 }}>
              Endpoint: <span className="mono">https://api.tokenfactory.nebius.com/v1/</span>
            </div>
          </div>

          <button className="btn btn-nv" disabled={busy} onClick={runOptimize}>
            <Play size={15} /> {busy ? "Running Nemotron-3 Pipeline..." : "Optimize Kernel & Plot Roofline"}
          </button>

          {selectedPreset && (
            <div>
              <div style={{ fontSize: 11.5, color: "var(--muted)", marginBottom: 4 }}>Baseline Kernel Preview:</div>
              <pre className="code mono" style={{ maxHeight: 220 }}>{selectedPreset.naive_code}</pre>
            </div>
          )}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          {!res ? (
            <div className="card" style={{ textAlign: "center", padding: 48, color: "var(--muted)" }}>
              <Sparkles size={30} color="#9be815" style={{ marginBottom: 10 }} />
              <div style={{ fontSize: 16, fontWeight: 700, color: "var(--text)" }}>Ready to Optimize CUDA &amp; Triton Kernels with NVIDIA Nemotron-3</div>
              <p style={{ maxWidth: 520, margin: "8px auto 0", fontSize: 13 }}>
                Select a GPU target (HGX B200, H200 SXM, H100, RTX 5090, L40S) and launch the multi-model Nebius Token Factory pipeline to inspect roofline ceilings, bottlenecks, and Tensor-Core Triton/CUDA rewrites.
              </p>
            </div>
          ) : (
            <>
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 12 }}>
                  <h2 style={{ margin: 0, fontSize: 16, display: "flex", alignItems: "center", gap: 7 }}>
                    <Zap size={16} color="#9be815" /> Hardware Roofline Verification ({res.roofline_after.gpu.name})
                  </h2>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    <span className="pill">{res.mode.toUpperCase()}</span>
                    <span className="pill" style={{ fontSize: 13 }}>Predicted Speedup: {res.predicted_speedup_x}x</span>
                  </div>
                </div>
                <RooflineSvg before={res.roofline_before} after={res.roofline_after} />
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 10, marginTop: 12 }}>
                  <div style={{ padding: 10, borderRadius: 9, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                    <div style={{ fontSize: 11, color: "var(--muted)" }}>BEFORE (NAIVE)</div>
                    <div className="mono" style={{ fontSize: 17, fontWeight: 800, color: "#fb7185" }}>{res.roofline_before.achieved_tflops} TFLOP/s</div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>{res.roofline_before.estimated_kernel_us} µs · {res.roofline_before.bottleneck}</div>
                  </div>
                  <div style={{ padding: 10, borderRadius: 9, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                    <div style={{ fontSize: 11, color: "var(--muted)" }}>AFTER (NEMOTRON-3)</div>
                    <div className="mono" style={{ fontSize: 17, fontWeight: 800, color: "#9be815" }}>{res.roofline_after.achieved_tflops} TFLOP/s</div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>{res.roofline_after.estimated_kernel_us} µs · {res.roofline_after.utilization_pct}% Peak</div>
                  </div>
                  <div style={{ padding: 10, borderRadius: 9, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                    <div style={{ fontSize: 11, color: "var(--muted)" }}>MODELS ORCHESTRATED</div>
                    <div className="mono" style={{ fontSize: 11.5, color: "#bbf7d0", marginTop: 3 }}>{res.models_used.triage}</div>
                    <div className="mono" style={{ fontSize: 11.5, color: "#22d3ee" }}>{res.models_used.synthesis}</div>
                  </div>
                </div>
              </div>

              <div className="card">
                <h3 style={{ margin: "0 0 8px", fontSize: 15, display: "flex", alignItems: "center", gap: 6 }}>
                  <Flame size={15} color="#f59e0b" /> Static Bottlenecks &amp; Nemotron-3 Synthesis
                </h3>
                <div style={{ display: "grid", gap: 6, marginBottom: 12 }}>
                  {(res.bottlenecks_detected || []).map((b: any, i: number) => (
                    <div key={i} style={{ padding: "8px 10px", borderRadius: 8, background: "rgba(245,158,11,0.1)", border: "1px solid rgba(245,158,11,0.35)", fontSize: 12.5 }}>
                      <strong className="mono">[{b.severity}] {b.category}:</strong> {b.detail}
                    </div>
                  ))}
                </div>
                <div style={{ fontSize: 13, color: "#d6e8da", lineHeight: 1.55, marginBottom: 12 }}>{res.nemotron_rationale}</div>
                <pre className="code mono" style={{ maxHeight: 360 }}>{res.optimized_code}</pre>
              </div>

              <div className="card">
                <h3 style={{ margin: "0 0 8px", fontSize: 14 }}>Tavily Live Grounding &amp; NVIDIA Reference Citations</h3>
                <div style={{ display: "grid", gap: 8 }}>
                  {(res.citations || []).map((c: any, idx: number) => (
                    <a key={idx} href={c.url} target="_blank" rel="noreferrer" style={{ color: "var(--text)", textDecoration: "none", padding: 10, borderRadius: 9, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                      <div style={{ fontWeight: 700, fontSize: 13, color: "var(--nv-bright)", display: "flex", alignItems: "center", gap: 6 }}>
                        {c.title} <ExternalLink size={12} />
                      </div>
                      <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 3 }}>{c.snippet}</div>
                    </a>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
