import React from "react";

interface RooflinePoint {
  arithmetic_intensity: number;
  achieved_tflops: number;
  peak_tflops: number;
  ridge_point: number;
  bottleneck: string;
  gpu: { name: string; hbm_bw_tb_s: number; bf16_tensor_tflops: number };
}

export const RooflineSvg: React.FC<{ before: RooflinePoint; after: RooflinePoint }> = ({ before, after }) => {
  const w = 640;
  const h = 250;
  const padL = 58;
  const padB = 38;
  const padT = 22;
  const padR = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minX = 0.25;
  const maxX = 2000;
  const minY = 1;
  const maxY = Math.max(after.peak_tflops * 1.35, 1200);

  const sx = (v: number) =>
    padL + ((Math.log10(Math.max(minX, Math.min(maxX, v))) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX))) * plotW;
  const sy = (v: number) =>
    padT + plotH - ((Math.log10(Math.max(minY, Math.min(maxY, v))) - Math.log10(minY)) / (Math.log10(maxY) - Math.log10(minY))) * plotH;

  const bw = after.gpu.hbm_bw_tb_s;
  const peak = after.peak_tflops;
  const ridge = peak / Math.max(bw, 0.01);

  const bx = sx(before.arithmetic_intensity);
  const by = sy(before.achieved_tflops);
  const ax = sx(after.arithmetic_intensity);
  const ay = sy(after.achieved_tflops);

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 255, background: "#050806", borderRadius: 10, border: "1px solid #233829" }}>
      {[1, 10, 100, 1000].map((v) => {
        const y = sy(v);
        if (y < padT || y > padT + plotH) return null;
        return (
          <g key={v}>
            <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#19281d" strokeDasharray="3 3" />
            <text x={padL - 8} y={y + 4} textAnchor="end" fill="#7c9684" fontSize="10" fontFamily="monospace">{v}</text>
          </g>
        );
      })}
      {[1, 10, 100, 1000].map((v) => {
        const x = sx(v);
        return (
          <g key={v}>
            <line x1={x} y1={padT} x2={x} y2={padT + plotH} stroke="#19281d" strokeDasharray="3 3" />
            <text x={x} y={h - 14} textAnchor="middle" fill="#7c9684" fontSize="10" fontFamily="monospace">{v} F/B</text>
          </g>
        );
      })}

      {/* Hardware Roofline Ceiling */}
      <polyline
        fill="none"
        stroke="#76b900"
        strokeWidth="2.6"
        points={`${sx(minX)},${sy(minX * bw)} ${sx(ridge)},${sy(peak)} ${sx(maxX)},${sy(peak)}`}
      />
      <text x={sx(ridge) + 8} y={sy(peak) - 6} fill="#9be815" fontSize="10.5" fontFamily="monospace">
        BF16 Tensor Ceiling ({peak} TFLOP/s · Ridge {ridge.toFixed(0)} F/B)
      </text>

      {/* Optimization Vector Arrow */}
      <line x1={bx} y1={by} x2={ax} y2={ay} stroke="#22d3ee" strokeWidth="2" strokeDasharray="5 4" />

      {/* Naive Kernel Point */}
      <circle cx={bx} cy={by} r="6.5" fill="#f43f5e" stroke="#fff" strokeWidth="1.5" />
      <text x={bx + 10} y={by + 4} fill="#fda4af" fontSize="10.5" fontFamily="monospace">
        BEFORE: {before.achieved_tflops} TFLOP/s
      </text>

      {/* Optimized Nemotron Kernel Point */}
      <circle cx={ax} cy={ay} r="7.5" fill="#9be815" stroke="#fff" strokeWidth="1.8" />
      <text x={ax - 10} y={ay - 10} textAnchor="end" fill="#bbf7d0" fontSize="11" fontWeight="700" fontFamily="monospace">
        AFTER (Nemotron): {after.achieved_tflops} TFLOP/s
      </text>

      <text x={14} y={h / 2} transform={`rotate(-90 14 ${h / 2})`} textAnchor="middle" fill="#7c9684" fontSize="10" fontFamily="monospace">
        TFLOP/s (log)
      </text>
    </svg>
  );
};
