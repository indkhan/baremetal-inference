# Validation & Oracle Protocol

## 1. Layer-by-Layer Tensor Oracle (Mandatory for Custom Kernels & Custom Engines)

Never debug a native kernel or custom bare-metal runtime purely by eyeballing generated outputs.

1. **Generate pinned golden dumps (`inference-lab/oracle/`):**
   - Run the trusted reference model (fixed revision, fixed prompt/input, deterministic greedy/seed) and save raw contiguous `float32` (or `.npy`) arrays for key checkpoints:
     - Input/embedding output (`00_embed.bin`)
     - Layer 0 intermediate stages (post-norm, attention/recurrent output, router logits, FFN/MoE output, block residual output)
     - Final norm & final logits/output (`99_logits.bin`)
   - Test **both** single-step decode (including step 0 → step 1 state update) and multi-token/batched prefill (8–16 tokens or real input frames).
   - If the full model cannot fit on the dev machine, generate 1-layer or 2-layer golden fixtures on host or an authorized reference system, and label any untested full-depth interaction explicitly.
2. **Verify every operator and kernel swap with `scripts/compare_tensors.py`:**
   ```bash
   python3 <SKILL_DIR>/scripts/compare_tensors.py oracle/L0_out.bin candidate/L0_out.bin --dtype f32
   # Or directory-level checkpoint sweep (reports first_diverging_checkpoint):
   python3 <SKILL_DIR>/scripts/compare_tensors.py oracle/ candidate/ --dtype f32
   # Per-row logit top-k agreement on multi-token dumps:
   python3 <SKILL_DIR>/scripts/compare_tensors.py oracle/logits.bin candidate/logits.bin --dtype f32 --rows 8 --topk 5
   ```
   - `compare_tensors.py` enforces strict default numerical tolerances per dtype (`f32`: `max_abs <= 1e-3`, `min_cos >= 0.9999`) unless explicitly overridden.
   - Always test **awkward edge shapes**: non-multiple-of-tile dimensions, tail chunks, zero/large activations, quantization boundary values, `-inf` masks, and NaN/Inf absence.
   - **Rule:** A fast kernel that fails the oracle is a bug, not a candidate. Fix it before benchmarking.

## 2. Task-Level Quality Gates

Pin model revision, tokenizer/preprocessor, held-out eval set, and sampling seed. Keep calibration data strictly separate from held-out evaluation data.

| Modality | Quality Checks | Performance Checks |
|---|---|---|
| **LLM** | Logits error (`compare_tensors.py`), held-out perplexity (PPL), task accuracy / instruction following, long-context recall & state stability | Prefill tok/s, decode tok/s, TTFT, p50/p95 inter-token latency, peak RSS/PSS/VRAM/page-cache vs context length |
| **Agentic / Coding LLM** | Compiled & executed code tests (edge cases, zero regex shortcuts), multi-tool JSON/schema & parameter accuracy (exact IDs, nested objects, multi-turn follow-ups), populated target-context needle recall (multi-depth) & synthesis, sustained non-repetitive prose, speculative/MTP acceptance rate, logit Top-1/Top-5 parity | Cold prefill tok/s at target context, warm multi-turn prefix-cache TTFT, sustained decode tok/s at target context, and host RAM headroom for co-resident agent tools |
| **ASR** | WER / CER across clean, noisy, multilingual, silence, timestamps, long audio | Real-Time Factor (wall/audio), first-partial and final latency, peak memory |
| **TTS** | Intelligibility, speaker/prosody fidelity, streaming continuity, objective + listening checks | First-audio latency, RTF, sustained streaming memory |
| **Vision / VLM** | Task accuracy / mAP / IoU across full native input resolutions | Per-image latency, throughput, peak memory |
| **Embeddings** | `recall@k`, `nDCG`, cosine ranking drift | Throughput (docs/s), p95 latency, memory |
| **Diffusion** | Prompt adherence, perceptual quality, human inspection at full step count & resolution | End-to-end latency, peak memory, energy |
| **Server / High-Concurrency** | Same modality quality gates under concurrent batching + prefix sharing | Goodput (tok/s/GPU or req/s) at p95 TTFT & p95 ITL SLOs, peak VRAM/RAM, $/1M tokens |

- Never invent a silent "acceptable quality loss" threshold. Report numerical and task drift transparently; obtain explicit user approval before accepting material quality degradation (e.g., aggressive low-bit quant, expert pruning, step/resolution reduction, or model substitution).
- **Rule — Compiled & Executed Functional Oracles (Zero Substring Shortcuts):** Never verify generated code or structured outputs by grepping for keywords. Always parse/compile and execute generated code against edge-case test vectors (zero, boundary, overflow, empty/malformed inputs), and validate JSON/tool schemas or modality outputs programmatically.
- **Rule — Gate Self-Tests & Operator-Precedence Hygiene:** Always parenthesize compound boolean clauses in eval predicates (e.g. `a and b and (c or d)`, never `a and b and c or d`), and test every quality gate on at least one known-good and one known-bad sample before trusting 100% pass rates.
- **Rule — Disclose Placement & Quantization Variance Honestly:** Under aggressive quantization or heterogeneous CPU/accelerator splits, minor floating-point rounding differences across placements can flip knife-edge outputs. Measure variance honestly and preserve higher-precision presets alongside speed-optimized presets.

## 3. Measurement Discipline

- **Warmup & Repeats:** Explicit warmup, then >= 3 repeats for quick screening and >= 7–10 for finalists. Report raw samples, median, min/max range, and CV%.
- **Cold vs Warm:** Measure cold startup / cold storage-streaming separately from warm steady-state; always disclose OS cache state.
- **Sustained vs Burst:** On thermally constrained devices (phones, tablets, laptops, SBCs), run sustained workloads (e.g. 60–120s or multi-hundred tokens) for finalists and inspect thermal/P-state telemetry.
- **Synchronize Async Accelerators:** Explicitly synchronize (`cudaDeviceSynchronize`, `MTLCommandBuffer waitUntilCompleted`, `vkQueueWaitIdle`, FastRPC sync) before stopping timers.
- **Live Telemetry Wrapper:** Run measurements via `scripts/benchmark.py` (with `--gpu` and `--pid <server_pid>` for persistent servers) so peak RSS (`ru_maxrss`/`PeakWorkingSetSize`), live 100 ms peak VRAM, min `sys_avail_mb`, peak GPU temperature, active P-states, energy/power (when readable), and `METRIC: {...}` lines are recorded automatically.

## 4. Contract Enforcement & Mandatory Audit-Until-Ceiling Gate

- Define immutable budgets once in `inference-lab/contract.json` (`*_max` caps and `*_min` floors) before `E001`. `scripts/record_experiment.py` automatically rejects `decision: "accepted"` if `oracle_status != "passed"`, if any contract cap/floor is violated, if required memory telemetry is missing, or if `raw_results` files are absent.
- Keep genuinely distinct Pareto trade-offs explicitly labeled `decision: "pareto"` and expose all verified presets cleanly in the deliverable.
- After combining accepted changes, perform a clean rebuild and live end-to-end smoke test of the shipped binary/launcher.
- **Never stop on self-assessment:** Follow the full autonomous independent Auditor loop, verdict schema, compaction-resume protocol, and programmatic ceiling check in [`references/audit-loop.md`](audit-loop.md) (`--ingest-audit` + `--check-ceiling`).
- Never claim global optimality from a finite search; report achieved % of measured roofline, remaining `< 10%` items, and any external/out-of-scope leaps transparently.
