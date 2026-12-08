# Optimization Atlas (Bottleneck → Technique Map)

Use this as a structured hypothesis generator after measuring your roofline. Pick the row matching your **measured** #1 bottleneck — never apply optimizations blindly.

| Measured Bottleneck | High-Leverage Experiments | Required Proof |
|---|---|---|
| **RAM / VRAM Capacity (OOM or LMK kill)** | Byte-class partitioning (hot vs cold); mixed-precision quantization (keep norms/routers/state high precision, 2–4 bit for experts/tables); static liveness-scheduled activation arena; `O_DIRECT` + bounded userspace LRU cache for cold experts/Engram tables; KV cache quantization / sliding window / MLA; strip framework overhead via custom C runtime | Peak RSS + PSS + VRAM + OS page cache stay within hard limit across full context & sustained run; zero swap thrashing; quality gate passed |
| **DRAM Weight Bandwidth (Decode GEMV bound)** | Lower-bit weight packing (Q4/Q3/Q2/IQ) with in-register dequant; hardware-native interleaved block layout; fused RMSNorm+QKV and fused SwiGLU/MoE FFN; keep hot weights/states in L2/SRAM; NUMA-local weight sharding; speculative/MTP decoding (verifying exact target distribution) | Measured effective GB/s approaching target DRAM ceiling; net decode tok/s win with quality parity |
| **Storage I/O (Flash / UFS / NVMe streaming bound)** | Contiguous 4 KB/16 KB page-aligned per-expert / per-table-entry packing; `O_DIRECT` / `io_uring` / async thread pool; double-buffered prefetch overlapped with compute (especially Engram/table lookups known from input tokens!); frequency-aware hot-expert LRU/LFU pinning; **sort prefill tokens by expert** so each expert loads once per prompt | Cold AND sustained I/O bytes/token, read latency, and end-to-end tok/s; flat OS page cache |
| **Compute (Prefill GEMM / Conv / Attention bound)** | Shape-specialized tiled GEMM on matrix units (`HMX`, `AMX`, `SME`, `i8mm`, Tensor Cores, `simdgroup_matrix`); chunked parallel scan for Gated DeltaNet/SSM prefill; FlashAttention-style tiled softmax; AOT compilation with exact target `-mcpu`/`-march` | Achieved GFLOP/s vs measured target ceiling; oracle numerical check; end-to-end TTFT / prefill tok/s gain |
| **On-Chip Scratch / Intermediate Traffic** | Fuse full MoE expert block (`gate+up+act+down+accum`) inside SRAM/VTCM/shared-memory; fuse QKV+RoPE+KV-write; in-place residual adds | Measured DRAM traffic reduction and stage latency drop |
| **Dispatch / Transfer / Sync Overhead** | CUDA/HIP Graphs; single Metal/Vulkan command buffer per token; persistent kernels; keep full layer on one accelerator; zero-copy shared buffers (ION/DMA-BUF/RPCRAM/Unified); pin CPU threads to Prime/P-cores only | Reduced host↔device transfer count and inter-kernel gap time in profiler |
| **KV / Recurrent State Scaling** | Quantized KV (FP8/Q8/Q4 per-head); paged KV allocator; separate fixed-size recurrent state (DeltaNet/Mamba) from growing softmax KV layers; prefix/state caching | Long-context accuracy + flat/bounded memory curve vs sequence length |
| **Startup / Binary / Power & Thermal** | Minimal zero-dependency native C/C++/Rust binary; flat pre-packed binary header (zero JSON/graph parsing at load); LTO; tune thread count / accelerator placement for sustained (60s+) thermal stability | Cold-start time, binary size, sustained tok/s (not just 2s burst), energy/token if readable |

---

## Modern Architecture-Specific Patterns

### Sparse MoE + Cold Lookup Tables (e.g., Qwen3/4-MoE, Qwen4 + Engram, DeepSeek-V3)
- **Exploit active vs total sparsity without altering routing:** Only `top_k` of `N` experts (e.g., 8 of 128 or 256) run per token. Keep dense layers, attention/recurrence, routers, norms, and shared experts in RAM; stream cold routed experts or Engram N-gram tables from UFS/NVMe when RAM is tight.
- **Prefill expert batching:** For a prompt of `T` tokens, bucket tokens by expert ID first. Instead of reading 8 experts × `T` times, read each hit expert **once** and run a batched GEMM!
- **Engram / N-gram lookup tables:** Lookup keys depend directly on token IDs — you can compute the disk offsets **before the transformer layers even finish** and prefetch asynchronously over UFS/NVMe so I/O latency is completely hidden!
- **Caution:** Any routing modification (expert dropping, router-threshold pruning, top-k reduction) is **lossy** — treat it as a separate experiment requiring explicit quality-gate approval.

### Hybrid Recurrent + Attention (Gated DeltaNet, Mamba-2, RWKV, Linear Attention)
- **Dual-mode kernels are mandatory:**
  - **Decode:** Rank-1 recurrent state update `S_t = alpha_t * S_{t-1} + ...` — O(1) memory, tiny FLOPs, fits in on-chip SRAM/L2!
  - **Prefill:** Never run decode's serial loop across 1,000 prompt tokens! Implement the **chunkwise parallel matrix form** (WY representation / chunked matmul) so prefill saturates matrix units (`HMX`/TensorCores/AMX/Metal) at 10–50× higher speed.
- **Numerical sensitivity:** Recurrent states accumulate across the entire sequence. Keep state matrices and decay/gate math in FP32 (or validated BF16/FP16 with long-context oracle checks) — aggressive state quantization causes silent drift on long prompts.

### Dense LLMs & Speculative / MTP Decoding
- Dense models cannot skip weights per token; the levers are mixed-precision quantization, hardware-native weight repacking, FlashAttention, KV compression, and layer-pipelined streaming if RAM < weights.
- If the model ships **Multi-Token Prediction (MTP)** heads or a compatible draft model, verify lossless rejection sampling (exact target distribution) and measure net tok/s including verification overhead.

### Non-LLM Modalities
- **ASR (Whisper / Conformer / Parformer):** Separate acoustic frontend (STFT/mel), encoder (fixed frame shapes — huge AOT/NPU win), decoder (KV cache + beam/greedy), VAD, and timestamps. Track **WER/CER** (including noisy/multilingual/silence) and **RTF** (wall time / audio duration).
- **TTS:** Acoustic model + vocoder + text frontend; optimize first-audio chunk latency and streaming continuity; verify intelligibility/naturalness.
- **Vision / VLM:** Separate image preprocessor/patchify, ViT/Conv encoder (compute-bound, great for NPU/GPU), and projector/LLM; never silently downsample input resolution.
- **Diffusion:** Denoiser blocks, cross-attention, VAE decoder; changing step count, CFG, or scheduler changes outputs — treat as explicit lossy trade-offs.
- **Embeddings:** Sequence-length bucketing, fused pooling/L2-norm; measure `recall@k` / `nDCG` alongside throughput.

---

## Anti-Patterns (False Wins to Reject)
- Comparing warm OS page-cache speed to cold storage speed without disclosing cache state.
- Claiming "fits in 6 GB RAM" while OS page cache or swap silently consumes 8 GB (which gets LMK-killed on Android).
- Benchmarking batch=1 micro-GEMV and extrapolating linearly to end-to-end tok/s without counting norms, attention, router, I/O, and synchronization.
- Reporting burst speed from the first 5 tokens on a phone before thermal throttling kicks in.
- Silently dropping context length, resolution, beam width, or quantization quality to inflate speed numbers.
