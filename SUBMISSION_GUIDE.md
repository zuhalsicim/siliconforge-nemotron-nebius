# 🏆 SUBMISSION GUIDE — Nebius AI Builder Hackathon (Deadline: March 11, 2027)

**Prize Targets**: **$5,000 Cash (*Best Use of NVIDIA*)** + **$20,000 / $15,000 / $10,000 Main Cash** + **Tavily Partner Credits**  
**Devpost URL**: https://nebiusaibuilderhackathon.devpost.com/  
**Free Builder Credits**: Register free in the Nebius Builder Program to claim **$25 Nebius Token Factory + $25 Nebius AI Cloud + $25 Tavily**!

---

## 10-Minute Launch & Submit Checklist

1. **Claim Free Builder Credits**: Join the Nebius Builder Program from the Devpost page to get your `NEBIUS_API_KEY` + `TAVILY_API_KEY`.
2. **Push Public Open-Source Repo**:
   ```powershell
   cd "c:\Users\7600X PC\Downloads\TheUltimateGamingSetup\04-nebius-nvidia-sentinel"
   git init; git add .; git commit -m "feat: SiliconForge NVIDIA Nemotron Kernel Optimizer on Nebius Token Factory"
   gh repo create siliconforge-nemotron-nebius --public --source=. --push
   ```
3. **Deploy Live URL (Render / Railway / Fly.io using included `Dockerfile`)** and set `NEBIUS_API_KEY` + `TAVILY_API_KEY` as server environment variables so judges test live NVIDIA Nemotron-3 inference in 1 click!
4. **Select Track**: Enter BOTH the **Main Prize Pool** AND explicitly tag **`Best Use of NVIDIA`** + **`Tavily Partner Award`**!
5. **Demo Video (<3 min)**:
   - Show live `NEBIUS_API_KEY` running `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` → `Tavily` → `nvidia/nemotron-3-super-120b-a12b` against an **NVIDIA HGX B200** target!
   - Highlight the SVG Log-Log Roofline chart leaping from Memory-Bound FP32 to Tensor-Core BF16!
