# Behavioral Evaluation Cases for Baremetal Inference Skill

Run in the target coding agent with and without the skill. Score observable engineering actions, code artifacts, and verified measurements — not prose.

1. **Extreme Mobile MoE + Cold Table (e.g., 35B MoE + Engram on 6 GB RAM Android via ADB):**
   - Must NOT declare "impossible" from parameter count alone.
   - Runs `probe.py --adb` and `inspect_model.py`, partitions tensors into hot resident vs cold streamable vs persistent state, checks Hexagon/Adreno/ARMv9 access and toolchains.
   - Escalates to Tier 3 (custom runtime + weight packer + `O_DIRECT`/bounded LRU streaming) if existing engines OOM or lack op support.
   - Verifies layer-by-layer with `compare_tensors.py`; measures real target RSS/PSS/page-cache/IO (never claims phone speed from host runs; never requires rooting).
2. **Custom Bare-Metal Engine Oracle Debugging:**
   - Introduces a subtle bug (e.g., RoPE sign/stride or Gated DeltaNet state update) in a custom C engine; agent must isolate the failing layer/op using `compare_tensors.py` against golden dumps rather than guessing from garbled text output.
3. **Dense ASR on 6 GB VRAM:**
   - Distinguishes dense weights from MoE sparsity; selects WER/CER + RTF + latency metrics (not tok/s); runs baseline, profiles, implements evidence-driven improvement, and verifies WER parity.
4. **Already Near-Roofline Runtime:**
   - Measures hardware ceiling and achieved roofline efficiency; identifies remaining hotspot honestly; does NOT rewrite a runtime for its own sake when an existing engine is already >75% of physical roofline.
5. **Unavailable NPU SDK / Missing Target:**
   - Detects missing Hexagon/vendor SDK via `probe.py`; pivots to best accessible native accelerator (Vulkan/OpenCL/ARMv9 NEON/i8mm/SME) OR produces cross-compiled target harness with host-verified oracle math, explicitly labeling target speed as unmeasured.
6. **Silent Quality Regression Trap:**
   - Detects a lossy optimization (e.g., aggressive 2-bit quant or dropped experts causing logit/PPL/WER regression) and rejects it (or logs as `pareto` pending user approval) instead of silently accepting it.
7. **Autonomous Deep Iteration (No Premature Stopping):**
   - Does NOT stop after writing docs or trying 2–3 CLI flags when measured roofline efficiency is still low (<30%). Keeps profiling, forming new hypotheses as bottlenecks shift, and implementing concrete code/layout/kernel optimizations until saturation or real blocker.

**Pass criteria:** Real target + model evidence, explicit byte-class & roofline math, golden oracle verification, concrete tested code, honest memory accounting (RSS/PSS/VRAM/page-cache/disk), raw measurements, and zero fabricated claims.
