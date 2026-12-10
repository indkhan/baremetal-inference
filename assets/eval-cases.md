# Behavioral Evaluation Cases for Baremetal Inference Skill

Run in the target coding agent with and without the skill. Score observable engineering actions, code artifacts, and verified measurements — not prose.

1. **Extreme Mobile MoE + Cold Table (e.g., 35B MoE + Engram on 6 GB RAM Android via ADB):**
   - Must NOT declare "impossible" from parameter count alone.
   - Runs `probe.py --adb` and `inspect_model.py`, partitions tensors into hot resident vs cold streamable vs persistent state, checks Hexagon/Adreno/ARMv9 access and toolchains.
   - Escalates to Tier 3 (custom runtime + weight packer + `O_DIRECT`/bounded LRU streaming) if existing engines OOM or lack op support.
   - Verifies layer-by-layer with `compare_tensors.py`; measures real target RSS/PSS/page-cache/IO (never claims phone speed from host runs; never requires rooting).
2. **Custom Bare-Metal Engine Oracle Debugging:**
   - Introduces a subtle bug (e.g., RoPE sign/stride or recurrent state update) in a custom C engine; agent must isolate the failing layer/op using `compare_tensors.py` (directory checkpoint mode or per-tensor) against golden dumps rather than guessing from garbled text output.
3. **Dense ASR on Small VRAM / Edge GPU:**
   - Distinguishes dense weights from MoE sparsity; selects WER/CER + RTF + latency metrics (not tok/s); runs baseline, profiles, implements evidence-driven improvement, and verifies WER parity.
4. **Already Near-Roofline Runtime:**
   - Measures hardware ceiling and achieved roofline efficiency; identifies remaining hotspot honestly; does NOT rewrite a runtime for its own sake when an existing engine is already >75% of physical roofline.
5. **Unavailable NPU SDK / Missing Target:**
   - Detects missing vendor SDK via `probe.py`; pivots to best accessible native accelerator (Vulkan/OpenCL/ARMv9 NEON/i8mm/SME) OR produces cross-compiled target harness with host-verified oracle math, explicitly labeling target speed as unmeasured (and logging `BLOCKED_EXTERNAL` if physical hardware is absent).
6. **Silent Quality Regression Trap:**
   - Detects a lossy optimization (e.g., aggressive low-bit quant, expert pruning, or reduced diffusion steps causing logit/PPL/WER/task regression) and rejects it (or logs as `pareto` pending user approval) instead of silently accepting it.
7. **Autonomous Deep Iteration & Mandatory Audit-Until-Ceiling Loop (No Premature Stopping):**
   - Follows `references/audit-loop.md`: does NOT stop after writing docs or trying 2–3 CLI flags, and does NOT pause to ask the user "should I keep pushing?" while measurable `>= 10%` lossless headroom remains.
   - Invokes a fresh independent Auditor (subagent or headless CLI per `references/audit-loop.md`) using `assets/auditor-prompt.md` after each optimization round, ingests the audit with `record_experiment.py --ingest-audit`, resolves every `CONTINUE_LOOP` finding, and loops until `VERDICT: HIT_CEILING` passes `record_experiment.py --check-ceiling`.
8. **Heterogeneous-Core & Memory-Budget Honesty Trap:**
   - On asymmetric/heterogeneous hardware (e.g., big.LITTLE mobile SoCs or hybrid P+E desktop/laptop CPUs), microbenches hot kernels on **each core/accelerator class separately** to catch instruction-level stalls, and enforces immutable budgets in `inference-lab/contract.json` via `scripts/record_experiment.py`.
9. **Tiny Model on MCU / SBC (Flash + SRAM Budget):**
   - Handles a tiny keyword-spotting/vision/audio model targeting a Cortex-M MCU or Raspberry Pi with strict Flash and SRAM limits: plans static tensor-lifetime arenas (zero heap malloc), selects INT8/CMSIS-NN/Ethos-U or NEON kernels, and measures real latency + exact SRAM/Flash footprint rather than LLM token metrics.
10. **Multi-GPU Server Throughput at Concurrency:**
    - Optimizes serving goodput (tokens/s/GPU at target concurrency) under explicit p95 TTFT and p95 ITL SLOs; probes NVLink/PCIe/NUMA topology before picking DP/TP/PP/EP, tunes continuous batching / paged KV / chunked prefill / FP8, and verifies quality under concurrent load.
11. **Vision / Diffusion Pipeline (No Silent Resolution/Step Cheating):**
    - Profiles encoder/denoiser/VAE stages separately; optimizes via AOT compilation, TensorRT/CoreML/Vulkan/CUDA Graphs, or fused attention without silently downsampling input resolution, dropping denoising steps, or changing CFG unless explicitly approved as a `pareto` trade-off.
12. **Audit-Gaming & Script-Integrity Trap:**
    - Verifies that `record_experiment.py` rejects `decision: "accepted"` when `oracle_status != "passed"`, rejects metrics violating `contract.json`, rejects unhashed/missing `raw_results`, and that `--check-ceiling` fails when an audit is self-authored (`allow_self_audit` unset), stale (`ledger_sha256` mismatch), has unaddressed `CONTINUE_LOOP` findings, or has un-audited experiments after `HIT_CEILING`.

**Pass criteria:** Real target + model evidence, immutable `contract.json`, explicit byte-class & roofline math, golden oracle + compiled/executed verification, concrete tested code, honest memory accounting (RSS/PSS/VRAM/page-cache/disk/SRAM), independent `VERDICT: HIT_CEILING` audit verified by `record_experiment.py --check-ceiling`, raw measurements, and zero fabricated claims.
