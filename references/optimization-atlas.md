# Optimization Atlas (Bottleneck → Technique Map)

Use this as a structured hypothesis generator after measuring your roofline. Pick the row matching your **measured** #1 bottleneck — never apply optimizations blindly.

| Measured Bottleneck | High-Leverage Experiments | Required Proof |
|---|---|---|
| **RAM / VRAM / SRAM Capacity (OOM, LMK kill, spill)** | Byte-class partitioning (hot vs cold); mixed-precision quantization (keep norms/routers/state high precision, lower bits for bulk weights/experts/tables); static liveness-scheduled activation arena; `O_DIRECT`/unbuffered I/O + bounded userspace LRU for cold weights/tables; KV quantization / sliding window / MLA; strip framework overhead via custom C/Rust runtime | Peak RSS + PSS + VRAM + OS page cache stay within hard contract limit across full context & sustained run; zero swap/WDDM spill; quality gate passed |
| **DRAM / VRAM Weight Bandwidth (Decode GEMV bound)** | Lower-bit weight packing (Q4/Q3/Q2/IQ/FP4) with in-register dequant; hardware-native interleaved block layout; fused RMSNorm+QKV and fused SwiGLU/MoE FFN; keep hot weights/states in L2/SRAM; NUMA-local weight sharding; lossless speculative / MTP decoding | Measured effective GB/s approaching target memory ceiling; net decode tok/s win with quality parity |
| **Storage I/O (Flash / UFS / NVMe streaming bound)** | Contiguous 4 KB/16 KB page-aligned per-expert / per-table-entry packing; `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` / `io_uring` / async handle pool; double-buffered prefetch overlapped with compute (especially token-indexed lookup tables!); score/frequency-aware hot-expert pinning; **sort prefill tokens by expert** so each expert loads once per prompt | Cold AND sustained I/O bytes/token, read latency, and end-to-end tok/s; flat OS page cache |
| **Compute (Prefill GEMM / Conv / Attention / Vision bound)** | Shape-specialized tiled GEMM on matrix units (`HMX`, `AMX`, `SME`, `i8mm`, Tensor Cores, `simdgroup_matrix`, MFMA); chunked parallel scan for linear-attention/SSM prefill; FlashAttention-style tiled softmax; AOT compilation with exact verified target `-mcpu`/`-march` | Achieved GFLOP/s vs measured target ceiling; oracle numerical check; end-to-end TTFT / prefill tok/s gain |
| **On-Chip Scratch / Intermediate Traffic** | Fuse full MoE expert block (`gate+up+act+down+accum`) inside SRAM/VTCM/shared-memory; fuse QKV+RoPE+KV-write; in-place residual adds | Measured DRAM traffic reduction and stage latency drop |
| **Dispatch / Transfer / Sync Overhead** | CUDA/HIP Graphs; single Metal/Vulkan command buffer per token; persistent kernels; keep full layer on one accelerator; zero-copy shared buffers (ION/DMA-BUF/Unified); isolate host/I/O threads from compute cores; remove thread-pool barriers on tiny vectors | Reduced host↔device transfer count and inter-kernel gap time in profiler |
| **KV / Recurrent State Scaling** | Quantized KV (FP8/Q8/Q4 per-head); paged KV allocator; separate fixed-size recurrent state (DeltaNet/Mamba) from growing softmax KV layers; prefix/state caching | Long-context accuracy + flat/bounded memory curve vs sequence length |
| **Startup / Binary / Power & Thermal** | Minimal zero-dependency native C/C++/Rust binary; flat pre-packed binary header (zero JSON/graph parsing at load); LTO; tune thread count / accelerator placement for sustained (60s+) thermal stability | Cold-start time, binary size, sustained tok/s (not just 2s burst), energy/token if readable |

---

## Modern Architecture & Workload Patterns

### Sparse MoE + Cold Lookup Tables
- **Exploit active vs total sparsity without altering routing:** Only `top_k` of `N` experts run per token. Keep dense core layers, attention/recurrence, routers, norms, and shared experts in fast memory; offload or stream cold routed experts and lookup tables from RAM or Flash/NVMe when memory is tight.
- **Avoid the RAM-residency / page-cache cliff:** Exceeding available multitasking RAM by even a few hundred MB on slow storage triggers catastrophic Belady page-cache thrashing (`2–6×` slowdown). Measure real available RAM, then apply surgical mixed-precision quantization (preserving boundary layers, dense attention/recurrent projections, embeddings, and routers at higher precision while compressing interior routed experts with an importance matrix) so working sets fit cleanly within contract limits.
- **Match quantization formats to compute vs bandwidth bottlenecks:** Grid-LUT formats (`IQ2`/`IQ3`) save bytes on VRAM-cached experts, whereas LUT-free bit-shift formats (`Q2_K`/`Q4_K`/repacked SIMD blocks) often decode `1.5–2×` faster on CPU SIMD when compute-bound. Asymmetric layouts (e.g., compact `gate/up` to maximize GPU cache capacity + LUT-free `down` for fast CPU misses) can dominate uniform quants.
- **Multi-token verify kernels & zero-alloc scratch:** When using speculative/MTP verification (`nt > 1`), group tokens sharing an expert and provide `dot2`/`dot3`/batched kernels so each weight block is decoded **once** instead of `nt` times; fuse weighted accumulation into preallocated scratch and avoid thread-pool barriers on tiny `<= 8`-vector ops.
- **Score-weighted expert caching & two-tier prefill scratch:** Rank GPU-cached experts by router-probability impact (not uniform frequency) so high-weight experts stay pinned in VRAM (100% lossless). Keep a small permanent prefill scratch for short turns and burst to large chunk scratch only on long prompts, releasing and reclaiming pool memory for expert caching afterward.
- **Prefill expert batching:** Bucket prompt tokens by expert ID first so each active expert loads **once** per prompt and runs as a batched GEMM instead of repeated GEMVs.
- **Token-indexed cold tables (Engram / PLE / N-gram):** Disk offsets depend directly on token IDs — compute offsets early and prefetch asynchronously over unbuffered I/O (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) into a small bounded userspace hot cache so I/O latency is hidden and OS page cache stays flat.
- **Caution on lossy compression & expert pruning:** Never trust short-horizon perplexity or single-turn logit probes alone when evaluating aggressive quantization, expert pruning, or tail-expert skipping! Pruning fine-grained MoE experts or double-quantizing sensitive projections can pass short logit checks while breaking real coding, tool-calling, or long-context reasoning. Always gate lossy changes on full end-to-end task oracles and keep lossless presets as the default.

### Hybrid Recurrent + Attention (Gated DeltaNet, Mamba-2, RWKV, Linear Attention)
- **Dual-mode kernels are mandatory:**
  - **Decode:** Rank-1 recurrent state update — O(1) memory, tiny FLOPs, fits in on-chip SRAM/L2.
  - **Prefill:** Never run decode's serial loop across long prompts! Implement the **chunkwise parallel matrix form** (WY representation / chunked matmul) so prefill saturates matrix units (`HMX`/TensorCores/AMX/Metal) at 10–50× higher speed.
- **Numerical sensitivity:** Recurrent states accumulate across the entire sequence. Keep state matrices and decay/gate math in FP32 (or validated BF16/FP16 with long-context oracle checks) — aggressive state quantization causes silent drift on long prompts.

### Dense LLMs & Speculative / MTP Decoding
- Dense models touch all weights per token; focus on mixed-precision quantization, hardware-native weight repacking, FlashAttention, KV compression, and layer-pipelined streaming if RAM < weights.
- Native **Multi-Token Prediction (MTP)** heads or suffix/ngram caches often beat external standalone draft models on small-VRAM hardware (external drafters steal VRAM from KV/expert caches and often have lower acceptance). Always verify lossless rejection sampling and measure net tok/s including verification cost.

### Multi-User / High-Throughput Server Workloads
- Single-stream decode latency (batch=1) and multi-user server goodput (batch=32..256) have opposite bottlenecks (memory-bandwidth bound vs compute/KV-capacity bound).
- Core levers: **continuous iteration-level batching**, **paged KV cache** (near-zero fragmentation), **chunked prefill** (prevents long prompts from stalling active decode users), **prefix / radix KV caching**, **disaggregated prefill & decode nodes**, **FP8/INT4 Tensor Core GEMM** (W4A8 / FP8 W8A8), and topology-matched **TP / PP / EP** parallelism.
- Measure **goodput** (tokens/s/GPU at target concurrency) under explicit **p95 TTFT** and **p95 ITL** SLOs, not just peak unconstrained batch throughput.

### Non-LLM Modalities
- **ASR (Whisper / Conformer / Parformer):** Separate acoustic frontend (STFT/mel), encoder (fixed frame shapes — major AOT/NPU win), decoder (KV cache + beam/greedy), VAD, and timestamps. Track **WER/CER** (clean, noisy, multilingual, silence) and **RTF** (wall time / audio duration).
- **TTS:** Acoustic model + vocoder + text frontend; optimize first-audio chunk latency and streaming continuity; verify intelligibility/naturalness.
- **Vision / VLM:** Separate image preprocessor/patchify, ViT/Conv encoder (compute-bound, ideal for NPU/GPU), and projector/LLM; never silently downsample input resolution.
- **Diffusion:** Denoiser blocks, cross-attention, VAE decoder; changing step count, CFG, or scheduler changes outputs — treat as explicit lossy trade-offs.
- **Embeddings:** Sequence-length bucketing, fused pooling/L2-norm; measure `recall@k` / `nDCG` alongside throughput.

---

## Anti-Patterns (False Wins to Reject)
- Comparing warm OS page-cache speed to cold storage speed without disclosing cache state.
- Claiming "fits in X GB RAM" while OS page cache, WDDM shared memory, or swap silently spills beyond budget.
- Benchmarking batch=1 micro-GEMV and extrapolating linearly to end-to-end speed without counting norms, attention, routing, I/O, and synchronization.
- Reporting 2-second burst speed on a phone or thin laptop before thermal throttling kicks in.
- Silently dropping context length, resolution, beam width, step count, or quality to inflate speed numbers.
