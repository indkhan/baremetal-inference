# Hardware, Model & Roofline Workbench

## 1. Target Inventory & Micro-Roofline

Run `scripts/probe.py` first (`--adb` for Android devices, `--ssh user@host` for remote Linux/SBC/server targets). Remember: **missing counters or permissions are unknowns, never zeros**, and **marketing TOPS/GB/s are never your true roofline**.

Measure actual physical ceilings safely on target (small disposable buffers/files, bounded time, no destructive tests or global cache-dropping):
1. **Effective DRAM Bandwidth & Hybrid Core Topology (GB/s):** Stream-copy / quantized dot-product microbench across a buffer larger than LLC (e.g., 64–128 MB) separately on **1 P-core, 1 E-core (or big vs little), P-only, physical P+E work-stealing, and SMT**. On hybrid CPUs (e.g. Alder Lake), some instructions (`vpinsrq`, `vpgatherqq`) run `3×` slower on E-cores even when fast on P-cores — per-core microbenches catch this in seconds!
2. **Effective Compute Ceiling & Active Power-State Verification (GFLOP/s or GOPS):** Dense GEMM at the model's real hidden/FFN dimensions and dtypes (e.g., FP16, INT8, Q4×INT8) on CPU/GPU/NPU. **Always run a warmup and log active GPU/PCIe P-state** (`nvidia-smi --query-gpu=pstate,clocks.gr,clocks.mem,clocks_throttle_reasons.active` or vendor equivalent) — never record idle P3/P8 GDDR6 or PCIe Gen1 clocks as the true hardware roofline!
3. **Storage Streaming Bandwidth & Latency (if cold weights/tables live on flash):**
   - Create a bounded disposable test file (e.g., 128–512 MB, delete afterward) on the target workload volume.
   - Measure sequential AND random aligned reads at real chunk sizes (4 KB, 16 KB, 64 KB, 256 KB, 1 MB) using `O_DIRECT` (Linux/Android), `FILE_FLAG_NO_BUFFERING` (Windows), or `F_NOCACHE` (macOS/iOS) to bypass OS page cache honestly.
   - Record queue-depth scaling (QD=1 vs QD=4/8 async threads).
4. **Host↔Accelerator Transfer & Dispatch Overhead:** Measure round-trip copy + empty kernel launch latency (CUDA/HIP/Metal/Vulkan/FastRPC).
5. **Usable Memory Headroom:** Record `MemAvailable`, swap usage, and (on Android/iOS) how much resident memory triggers OS eviction/LMK.

## 2. Host-to-Target Cross-Compile & Run Workflow

For mobile, embedded, or remote targets:
- Keep build scripts deterministic and one-command reproducible (`bench/build_target.sh` or `.ps1`).
- Record exact compiler version, target triple (`aarch64-linux-android34`, `hexagon-unknown-elf`, etc.), and optimization flags (`-O3 -mcpu=...`).
- Automate `build -> push -> run -> pull_metrics` so every closed-loop iteration takes seconds, not manual copy-paste.
- Always run binary integrity checks (exit code, target architecture, oracle tensor check) before trusting any timing number.

## 3. Model Inventory (Zero-Overhead Header Inspection)

Run `scripts/inspect_model.py <model_dir_or_file> --out inference-lab/model_audit.json`.
- Parses `config.json`, `model.safetensors.index.json`, `.safetensors`, and `.gguf` headers directly without materializing multi-GB tensors in RAM.
- Always cross-check against the pinned modeling code (no `trust_remote_code=True` execution without review) to catch tied weights (`lm_head` == `embed_tokens`), implicit buffers, Engram/N-gram tables, hybrid layer patterns (e.g., 3 Gated DeltaNet layers per 1 Softmax Attention layer), and pre/post-processing stages.

## 4. Memory & Roofline Accounting Formulas

Use exact accounting — never confuse storage bytes with peak working RAM:

- **Packed weight lower bound:** `P * bits / 8` bytes **plus** scales/zero-points/block-headers/alignment padding (typically +3% to +15% for 4-bit block quants; +10% to +25% for 2–3 bit quants).
- **Peak working RAM:**
  `Resident Hot Weights + Cold Cache Cap + Persistent States (KV + Recurrent) + Peak Live Activation Arena + Staging/DMA Buffers + Allocator/Runtime Overhead`
  Separately measure and report: **Process RSS**, **PSS**, **Accelerator/VRAM**, **OS Page Cache delta**, and **Swap delta**. On unified-memory hardware (Apple Silicon, Android SoCs, Jetson), never double-count CPU + GPU views of the same physical pages.
- **Attention KV cache bytes (per softmax layer):**
  `2 * batch * tokens * num_kv_heads * head_dim * bytes_per_elem`
  (Adjust for GQA/MQA, MLA latent dimension, sliding window cap, and hybrid models where only a fraction of layers use softmax attention!)
- **Recurrent state bytes (Gated DeltaNet / Mamba / Linear Attention):**
  Fixed `O(1)` w.r.t. sequence length! E.g. `num_recurrent_layers * num_heads * head_k_dim * head_v_dim * bytes_per_elem` (+ short conv state).
- **Stage Roofline Lower Bound:**
  `t_stage >= max(FLOPs / measured_compute_rate, bytes_DRAM / measured_DRAM_bw, bytes_disk_miss / measured_storage_bw)`
  Compare observed stage time against this lower bound to compute **Hardware Efficiency (%)**.
  - Efficiency < 20% → major kernel, dispatch, fusion, or layout win available!
  - Efficiency > 70% → approaching physical ceiling; next win requires changing data movement (lower bit-width, sparsity, fusion, batching, or speculative/MTP decoding).
