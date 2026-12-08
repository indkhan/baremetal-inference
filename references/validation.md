# Validation & Oracle Protocol

## 1. Layer-by-Layer Tensor Oracle (Mandatory for Custom Kernels & Custom Engines)

Never debug a native kernel or custom bare-metal runtime purely by eyeballing generated text.

1. **Generate pinned golden dumps (`oracle/`):**
   - Run the trusted reference model (fixed revision, fixed prompt/input, deterministic greedy/seed) and save raw contiguous `float32` binary arrays for key checkpoints:
     - Token embedding output (`embed.bin`)
     - Layer 0 intermediate stages (post-norm, attention/DeltaNet output, router logits, MoE output, block residual output)
     - Final norm & final logits (`logits.bin`)
   - Test **both** single-token decode (including step 0 → step 1 state update) and multi-token prefill (8–16 tokens).
   - If the full model cannot fit on the dev machine, generate 1-layer or 2-layer golden fixtures on host or an authorized reference system, and label any untested full-depth interaction explicitly.
2. **Verify every operator and kernel swap with `scripts/compare_tensors.py`:**
   ```bash
   python scripts/compare_tensors.py oracle/L0_out.bin candidate/L0_out.bin --dtype f32 --max-abs 1e-3 --min-cos 0.9999
   ```
   - Also check `--topk 5` on `logits.bin` to verify greedy and top-k token agreement.
   - Always test **awkward edge shapes**: non-multiple-of-tile dimensions, tail chunks, zero/large activations, quantization boundary values, and NaN/Inf absence.
   - **Rule:** A fast kernel that fails the oracle is a bug, not a candidate. Fix it before benchmarking.

## 2. Task-Level Quality Gates

Pin model revision, tokenizer, preprocessing, prompt/eval set, and sampling seed. Keep calibration data strictly separate from held-out evaluation data.

| Modality | Quality Checks | Performance Checks |
|---|---|---|
| **LLM** | Logits error (`compare_tensors.py`), held-out perplexity (PPL), task accuracy / instruction following, long-context recall & state stability | Prefill tok/s, decode tok/s, TTFT, p50/p95 inter-token latency, peak RSS/PSS/VRAM/page-cache vs context length |
| **ASR** | WER / CER across clean, noisy, multilingual, silence, timestamps, long audio | Real-Time Factor (wall/audio), first-partial and final latency, peak memory |
| **TTS** | Intelligibility, speaker/prosody fidelity, streaming continuity, objective + listening checks | First-audio latency, RTF, sustained streaming memory |
| **Vision / VLM** | Task accuracy / mAP / IoU across real input resolutions | Per-image latency, throughput, peak memory |
| **Embeddings** | `recall@k`, `nDCG`, cosine ranking drift | Throughput (docs/s), p95 latency, memory |
| **Diffusion** | Prompt adherence, perceptual quality, human inspection | End-to-end latency, peak memory, energy |

- Never invent a silent "acceptable quality loss" threshold. Report numerical and task drift transparently; obtain explicit user approval before accepting material quality degradation (e.g., aggressive 2-bit quant, expert pruning, or model substitution).

## 3. Measurement Discipline

- **Warmup & Repeats:** Explicit warmup, then >= 3 repeats for quick screening and >= 7–10 for finalists. Report raw samples, median, min/max range, and CV%.
- **Cold vs Warm:** Measure cold startup / cold flash-streaming separately from warm steady-state; always disclose OS cache state.
- **Sustained vs Burst (Especially Mobile):** On phones/laptops, run a sustained test (e.g., 60–120s or multi-hundred tokens) for finalists to expose thermal throttling, page-cache creep, or LMK pressure.
- **Synchronize Async Accelerators:** Explicitly call `cudaDeviceSynchronize` / `MTLCommandBuffer waitUntilCompleted` / `vkQueueWaitIdle` / FastRPC sync before stopping timers.
- **Native Instrumentation:** Use `scripts/benchmark.py` for whole-process wall time + peak RSS + parsing structured `METRIC: {...}` JSON lines emitted by your native C/C++/Rust harness (prefill tok/s, decode tok/s, stage breakdowns, flash bytes read).

## 4. Decision & Stopping Gates

- Reject any candidate that fails oracle/quality gates, hits OOM/LMK/swap-thrashing, or does not beat baseline beyond measurement noise.
- Keep **Pareto-optimal** trade-offs (e.g., 4-bit high-quality vs 3-bit lower-RAM) explicitly labeled as `decision: "pareto"`.
- After combining accepted changes, do a **clean rebuild and clean end-to-end run** to catch regressions or interaction bugs.
- Never claim global optimality from a finite search; report achieved % of measured roofline and the highest-leverage next ideas.
