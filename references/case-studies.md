# Case Studies & Co-Design Seeds

These real-world reference points illustrate *how* seemingly impossible deployments are achieved through first-principles co-design. Treat public claims as hypotheses to verify on your target, not guaranteed numbers.

---

## 1. Qwen4-35B-A3B + 20B Engram on Galaxy Z Fold 8 in ~6 GB RAM *(Unverified Public Report)*

- **Source:** https://x.com/redp314/status/2130027338125721705 (corroborating summary: https://www.promppy.com/item/3627382)
- **Author-reported result (unverified here):** Custom hand-coded bare-metal C runtime targeting Qualcomm **Hexagon v81** NPU on a 12 GB Galaxy Z Fold 8, reported as running Qwen4-35B-A3B + 20B Engram table in **~6 GB RAM** at **~520 tok/s prefill** and **~22 tok/s decode** (verify against actual model revision and target hardware before citing as baseline).
- **The 5 co-design principles illustrated:**
  1. **Total params ≠ active params ≠ resident RAM:** Active parameters per token are a small fraction of total sparse MoE + lookup-table size.
  2. **Bypass generic frameworks when overhead dominates:** Minimal single-model C runtime directly targeting the accelerator eliminates framework memory overhead, graph interpreter overhead, and unsupported-op CPU fallbacks.
  3. **On-chip SRAM (VTCM) fusion:** Fusing the MoE block inside on-chip SRAM keeps intermediate activations off DRAM.
  4. **Custom matrix kernel for novel recurrence:** Dedicated chunked matrix kernel for Gated DeltaNet avoids slow scalar CPU fallback during prefill.
  5. **Storage-backed cold table streaming:** Streaming the cold N-gram table directly from UFS flash trades tiny prefetchable reads for >10 GB of RAM savings.
- **Transferable rule:** Whenever a model looks "3× too big for RAM," immediately separate hot compute weights, sparse experts, cold lookup tables, and recurrent vs attention state — then co-design disk layout, SRAM fusion, and custom kernels around the target's real hierarchy. (Do *not* assume a dense model has the same sparse access properties!)

---

## 2. Qwen4-35B-A3B + 10.73 GiB Engram at 60K–128K Context on a 16 GB Windows Laptop *(Verified In-Repo)*

- **Full Interactive Benchmark Report:** [`benchmarks/qwen4-35b-laptop/index.html`](../benchmarks/qwen4-35b-laptop/index.html) | [`benchmarks/qwen4-35b-laptop/report.md`](../benchmarks/qwen4-35b-laptop/report.md)
- **Target:** Intel Core i5-12450HX (4P+4E Alder Lake, 256-bit VEX `AVX-VNNI`, no AVX-512) + 16 GB DDR5 (`45.1 GB/s` 8-phys) + RTX 3050 6 GB (`6,003 MiB` usable, WDDM spill cliff `~5,790 MiB`) + Micron NVMe (`0.89 GB/s`).
- **Verified result (`E001` off-the-shelf `llama.cpp` → `E030` 5-round bare-metal runtime + surgical quant co-design):**
  - **60K sustained prose decode:** `3.56 → 20.68 tok/s` (**`5.81×`**, at `4.5×` longer context)
  - **20-tool assistant decode:** `4.80 → 29.53 tok/s` avg (`33.8–35.3` peak, **`6.15–6.91×`**), `7–8s` cold 1.9K TTFT (`3.7×` faster than naive dynamic prefill)
  - **60K cold prefill:** `51.8 → 251.7–272.7 tok/s` (`296` peak, **`5.0–5.3×`**); **warm 60K TTFT:** `6.15s → 2.16s` (**`110.9×`** prefix speedup)
  - **Memory citizenship:** `5,760 MiB` VRAM (`243 MiB` free, **`2,974` GPU experts @ 4K / `2,296` @ 60K = `65.4%` hit rate**, zero WDDM spill), `6,656 MB` hard WS cap, `10.73 GiB` Engram streamed via `FILE_FLAG_NO_BUFFERING` QD=8 + 64 MB hot cache (`5.8 ms`).
- **5 key transferable discoveries:**
  1. **Surgical asymmetric MoE co-design beat both uniform quants and pruning:** Interior `gate/up = IQ2_XXS` + `down = Q2_K` (all 256 experts intact, boundary/dense layers verbatim) beat unpruned all-`Q2_K` by `+20%` decode / `+34%` prefill, whereas pruning 25% of experts broke real coding & 20-tool tasks despite `100%` Top-5 short-logit parity.
  2. **Per-core microbenchmarking caught a `3×` E-core instruction cliff:** Replacing `vpinsrq`/`vpgatherqq` with pure-integer XMM loads + L1d scales + dual accumulators lifted E-cores `2.95×` and `4P+3E` `+18.4%` (0-ULP bit-exact).
  3. **Auditing static/lazy VRAM allocations + bypassing WDDM shadow deduction:** Dynamic sparse-index pools, device-mapped host backup states, gated unused scratch, and `nvml.dll` physical VRAM sizing reclaimed `~900 MiB` of real GDDR6 without crossing the WDDM spill cliff.
  4. **Compiled/executed C oracles caught silent false passes:** Source inspection + MSVC-compiled 12-vector tests caught a KV quant regression that regex/substring tests missed.
  5. **3 rounds of independent Auditor subagent loops** (`R1 → R2 → R3 VERDICT: HIT_CEILING`) uncovered `~+35%` cumulative real-world wins and 3 subtle bugs that single-pass self-assessment missed.

---

## 3. Storage-Backed MoE & Edge Native Runtime Seeds

Investigate these architectures and codebases when researching similar targets:

- **Geode** (`https://github.com/sergqwer/geode`) — Android native CPU/GPU/NPU kernels and expert streaming for mobile MoE inference.
- **Swiftlet** (`https://github.com/leonickson1/Swiftlet`) — Storage-backed MoE inference and LRU expert-cache experiments on Apple hardware (`F_NOCACHE` / NVMe streaming).
- **SSDMoE** (`https://github.com/RasoulNik/ssdmoe`) — On-demand SSD expert streaming and caching; carefully inspect whether any routing heuristics alter outputs (treat lossy routing changes separately).
- **Minimal Single-Model C Engines (`llama2.c` / `llm.c` / custom Metal/CUDA/HVX runtimes)** — Study the pattern: offline weight packer → flat aligned binary file → minimal zero-dependency native runtime → incremental replacement of hot matmul/attention/recurrence loops with target SIMD/matrix kernels.

---

## 4. Key Transferable Lessons Across All Case Studies

1. **Co-design the file format with the kernel:** Generic `.safetensors`/`.gguf` layouts force runtime shuffling or scattered reads. Repacking weights into contiguous per-expert 4 KB-aligned blocks + SIMD-interleaved nibbles unlocks both storage speed and register-level throughput.
2. **Prefill and Decode are two different engines sharing one weight file:** Optimizing only decode leaves TTFT awful; optimizing only prefill leaves generation sluggish. Design dedicated GEMM/chunked-scan/expert-batched paths for prefill and dedicated GEMV/rank-1/prefetch paths for decode.
3. **Control the OS cache explicitly:** Under tight RAM caps, leaving caching to `mmap` hands memory-pressure control to the OS page cache and invites LMK kills or page-cache thrashing. Explicit unbuffered I/O + bounded userspace LRU gives deterministic RAM bounds.
