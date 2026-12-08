# Custom Bare-Metal Engine Playbook

Read this when existing frameworks (`llama.cpp`, ONNX Runtime, QNN, MLX, ExecuTorch) cannot meet hard RAM/VRAM caps, lack support for a model's novel ops (e.g., Gated DeltaNet, Engram tables), waste on-chip SRAM, or leave major roofline headroom on the table.

**Golden rule:** Never write a 2,000-line optimized NPU/SIMD engine in one shot. Build it in **6 strict vertical stages**, verifying numerical parity against a golden tensor oracle at every stage.

---

## Stage 1: Byte-Class Partitioning & Memory Map (Before Writing Code)

Run `scripts/inspect_model.py` and classify every tensor into one of four residency tiers:

| Residency Tier | Typical Tensors | Target Location | Layout Requirement |
|---|---|---|---|
| **Tier A: Always-Hot Resident** | Norms, routers, attention QKV/O, recurrent/DeltaNet weights, shared experts, small embeddings/lm_head | Pinned DRAM / Unified RAM (or VRAM) | Packed for target SIMD/matrix tile width (e.g. 64B/128B aligned) |
| **Tier B: Cold / Sparse Streamable** | Routed MoE experts, huge Engram / N-gram lookup tables, giant vocab tables (if too big for RAM) | UFS / NVMe flash + bounded userspace LRU cache in RAM | **Contiguous per-expert / per-entry blocks, 4 KB or 16 KB page-aligned** for `O_DIRECT` |
| **Tier C: Persistent State** | Attention KV cache, DeltaNet/Mamba recurrent state matrices | RAM (or on-chip SRAM if tiny) | Contiguous per-layer, quantized if validated (e.g. FP16/FP8/Q8 KV; keep recurrent state FP32/BF16 unless proven safe) |
| **Tier D: Transient Scratch Arena** | Layer activations, QKV projections, MoE intermediate up/gate/down buffers | Single static arena; **fit hot sub-blocks inside on-chip SRAM / VTCM / L2** | Liveness-aliased static offsets; zero runtime `malloc`/`free` |

**Memory Sanity Check:**
`Tier A + LRU Cache Cap + Tier C (at target context) + Tier D + Runtime/OS Overhead <= Hard RAM Limit (with OS headroom!)`
If `Tier A` alone exceeds the RAM limit, compute mixed-precision quant budgets (e.g., 4-bit/3-bit/2-bit for dense FFN/experts, 6/8-bit for attention/routers/norms) or layer-streaming (double-buffered layer loading from flash).

---

## Stage 2: Build the Layer-by-Layer Golden Tensor Oracle

Debugging a custom inference engine from final text output is nearly impossible — one sign flip in RoPE or one bad stride in Gated DeltaNet causes total gibberish with zero signal.

1. Run the trusted reference implementation (PyTorch/HF/official repo on host, or 1–2 layers if huge) on two deterministic inputs:
   - **Decode oracle:** 1 token (e.g. BOS or a known token ID) at position 0 and position 1 (tests state/KV update!).
   - **Prefill oracle:** 8–16 tokens (tests causal masking, batched GEMM, chunked recurrence, and MoE token grouping).
2. Dump raw contiguous `float32` binary files (`oracle/*.bin`) for:
   - `embed.bin` (after token embedding lookup)
   - `L0_norm1.bin`, `L0_attn_or_deltanet.bin`, `L0_post_attn.bin`
   - `L0_router_logits.bin`, `L0_moe_out.bin`, `L0_out.bin`
   - `final_norm.bin`, `logits.bin` (for at least the last token)
3. Verify every operator and layer you write using `scripts/compare_tensors.py`:
   - FP32 scalar reference pass: expect `max_abs_err < 1e-4`, `cos_sim > 0.99999`.
   - Quantized / FP16 / NPU pass: measure exact drift against both FP32 oracle and quantized reference; check top-1 / top-5 logit agreement.

---

## Stage 3: Offline Target-Native Weight Packer

Never parse JSON/safetensors/GGUF tensor layouts in the hot path of a bare-metal runtime, and never accept upstream quantization layouts if they fight your target's SIMD/matrix unit.

Write a dedicated offline converter (`src/pack_weights.py` or `src/packer.c`):
1. **Split hot vs cold files:**
   - `model_hot.bin`: single flat file with a tiny binary header (magic, version, hyperparams, tensor offset table), every tensor aligned to cache-line / DMA boundary (64B / 128B / 4KB).
   - `model_cold.bin` (if streaming MoE experts or Engram/N-gram tables): each expert `(layer, expert_id)` or table bucket stored as **one contiguous, 4 KB-aligned chunk** so one `pread` / async DMA fetches the entire expert in a single sequential I/O!
2. **Pre-transpose and pre-pack for the target kernel:**
   - Fold scales/norms where mathematically exact (e.g., absorb static scales if invariant).
   - Interleave quantized weights into the exact register/tile order your GEMV/GEMM kernel consumes (e.g., 4-bit nibbles grouped in pairs for ARM `udot`/`i8mm`, Hexagon HVX 128-byte vectors / HMX tiles, AVX-512 VNNI blocks, or GPU warp-coalesced tiles) so the runtime does **zero bit-shuffling overhead** during decode!
3. **Store scales/zero-points adjacent to their weight blocks** (interleaved block structs) to avoid extra cache-line misses and pointer chasing.

---

## Stage 4: Scalar C/C++/Rust Vertical Slice (Correctness First)

Before touching NPU SDKs, Vulkan shaders, or assembly:
1. Write a clean, single-file or tiny-module C99/C++17/Rust engine (~400–1,000 lines) with:
   - Static arena allocator (`arena_alloc` with explicit lifetime scopes; zero heap churn during generation).
   - Exact implementations of RMSNorm, RoPE, Softmax Attention / GQA / MLA, Gated DeltaNet / SSM recurrence, MoE top-k router + SwiGLU FFN, Engram/table lookup, and sampling.
2. Run **1-layer mode first**, compare every dumped intermediate tensor against Stage 2 oracle via `scripts/compare_tensors.py`. Fix every single discrepancy until exact parity.
3. Expand to full model, compile for host AND cross-compile for target, run on target, and record your **Baseline Custom Engine** speed & peak RSS/PSS.

---

## Stage 5: Hardware-Native Kernels & On-Chip SRAM/VTCM Fusion

Now replace the measured #1 hotspot one operator at a time, re-running `compare_tensors.py` + target benchmarks after each swap:

1. **Separate Decode (Batch=1) and Prefill (Batch=N) kernels:**
   - **Decode (`M=1`):** Strictly memory-bandwidth or storage-I/O bound. Use quantized GEMV with wide SIMD loads, register accumulation, minimal synchronization, and aggressive weight prefetching.
   - **Prefill (`M=N`):** Compute bound. Use tiled GEMM exploiting matrix engines (`HMX`, `AMX`, `SME`, `i8mm`, Tensor Cores, Vulkan cooperative matrix). For MoE prefill, **group/sort tokens by selected expert** so each expert's weights are fetched from RAM/flash **once per prompt batch** instead of once per token (10–30× I/O savings!).
   - **Hybrid Recurrence (Gated DeltaNet / Mamba / Linear Attention):** Use rank-1 state update for decode (fits right in L1/L2/SRAM!), and **chunked matrix-multiply form** for prefill so prefill runs on the matrix unit instead of a slow token-by-token serial loop!
2. **On-Chip SRAM / VTCM / Shared-Memory Block Fusion:**
   - Check your target's fast on-chip SRAM size (e.g., Qualcomm Hexagon VTCM = 4–8 MB, GPU shared memory = 48–228 KB/SM, Apple/ARM L2 = 4–16 MB).
   - Fuse consecutive ops so intermediate activations **stay in on-chip SRAM and never spill to DRAM**:
     - `RMSNorm + QKV projection`
     - Entire `MoE Expert FFN` (`gate_proj` + `up_proj` + `SiLU(gate)*up` + `down_proj` + weighted accumulate into residual) tiled into SRAM/VTCM!
     - `Q*K^T + scale + mask + softmax + *V` (FlashAttention-style tiling).
3. **Eliminate CPU↔Accelerator Ping-Pong:**
   - Keep the full token loop (or entire transformer block) on the accelerator when possible, or overlap CPU glue ops (routing, Engram lookup, UFS prefetch) asynchronously with accelerator execution.

---

## Stage 6: Storage-Backed Streaming (UFS / NVMe) Without OOM or LMK Kills

When total model weights or lookup tables exceed available RAM (e.g., 20 GB+ weights or 11.5 GB Engram table on a 6 GB RAM budget):

1. **Beware naive `mmap()` on mobile/low-RAM OSes!**
   - `mmap` lets the OS page cache silently grow until Android's Low Memory Killer (LMK) kills your process, or causes synchronous major page faults inside compute threads.
   - **Preferred pattern for strict RAM caps:** Open cold files with `O_DIRECT` (POSIX/Linux/Android; `F_NOCACHE` on macOS/iOS; `FILE_FLAG_NO_BUFFERING` on Windows) using 4 KB-aligned buffers, `pread()` / `io_uring` / dedicated async I/O thread pool, and a **fixed-size userspace LRU/LFU cache** (e.g., 1.5–2.5 GB hard cap) for hot experts/table pages.
   - If `O_DIRECT` is unavailable on a specific filesystem, pair `pread` with `posix_fadvise(..., POSIX_FADV_DONTNEED)` after reads and verify actual OS page cache growth!
2. **Double-Buffered Async Prefetch (Hide Flash Latency Behind Compute):**
   - For sparse tables (like Engram / N-gram tables whose indices are known directly from the input token IDs!), issue **async flash reads for layer `L+1` or all upcoming layers BEFORE or WHILE layer `L` computes**!
   - For MoE experts, compute router logits as early as possible (or use top-k prefetching / hot-expert pinning from Zipfian frequency skew) and overlap loading expert `k+1` into Staging Buffer B while computing expert `k` from Staging Buffer A.
3. **Measure BOTH Cold and Sustained I/O:**
   - Verify actual bytes read from block device (`/proc/self/io` `read_bytes` or `rchar` vs `read_bytes`), verify RSS + PSS + OS Cached stay flat over 100+ generated tokens, and verify no swap thrashing.
