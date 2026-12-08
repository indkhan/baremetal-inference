# Case Studies & Co-Design Seeds

These real-world reference points illustrate *how* seemingly impossible deployments are achieved through first-principles co-design. Treat public claims as hypotheses to verify on your target, not guaranteed numbers.

---

## 1. Qwen4-35B-A3B + 20B Engram on Galaxy Z Fold 8 in ~6 GB RAM (Paolo Rosson, Dec 2026)

- **Source:** https://x.com/redp314/status/2130027338125721705 (corroborating summary: https://www.promppy.com/item/3627382)
- **Reported result:** Custom hand-coded bare-metal C runtime targeting Qualcomm **Hexagon v81** NPU on a 12 GB Galaxy Z Fold 8, running Qwen4-35B-A3B + 20B Engram table in **~6 GB RAM** at **~520 tok/s prefill** and **~22 tok/s decode** (author claims; verify against actual model revision and target hardware).
- **Why off-the-shelf engines failed — and the 5 exact co-design principles that made it possible:**
  1. **Total params ≠ active params ≠ resident RAM:** Qwen4-35B-A3B activates only ~3B parameters per token, and the 20B Engram lookup table is sparse N-gram storage, not dense matrix compute.
  2. **Bypass generic frameworks:** Hand-coded minimal C runtime directly targeting the single model and Hexagon v81 NPU — eliminating framework memory overhead, graph interpreter overhead, and unsupported-op CPU fallbacks.
  3. **On-chip SRAM (VTCM) fusion:** Fused the MoE block inside the Hexagon NPU's **8 MB on-chip VTCM**, keeping intermediate activations completely off DRAM.
  4. **Custom matrix kernel for novel recurrence:** Built a specialized **Gated DeltaNet** kernel targeting the NPU matrix unit (enabling ~520 tok/s prefill instead of falling back to slow scalar CPU loops).
  5. **Storage-backed cold table streaming:** Streamed the **11.5 GB** Engram table directly from **UFS flash storage** instead of holding it in RAM — trading a tiny, prefetchable UFS read per token for 11.5 GB of RAM savings!
- **Transferable rule:** Whenever a model looks "3× too big for RAM," immediately separate hot compute weights, sparse experts, cold lookup tables, and recurrent vs attention state — then co-design disk layout, SRAM fusion, and custom kernels around the target's real hierarchy. (Do *not* assume a dense 35B model has the same sparse access properties!)

---

## 2. Storage-Backed MoE & Edge Native Runtime Seeds

Investigate these architectures and codebases when researching similar targets:

- **Geode** (`https://github.com/sergqwer/geode`) — Android native CPU/GPU/NPU kernels and expert streaming for mobile MoE inference.
- **Swiftlet** (`https://github.com/leonickson1/Swiftlet`) — Storage-backed MoE inference and LRU expert-cache experiments on Apple hardware (`F_NOCACHE` / NVMe streaming).
- **SSDMoE** (`https://github.com/RasoulNik/ssdmoe`) — On-demand SSD expert streaming and caching; carefully inspect whether any routing heuristics alter outputs (treat lossy routing changes separately).
- **Qwen4 Official Source** (`https://github.com/QwenLM/Qwen4`) — Always inspect exact modeling code, hybrid layer ratios, Engram lookup structure, and tensor manifests at a pinned commit.
- **Minimal Single-Model C Engines (`llama2.c` / `llm.c` / custom Metal/CUDA/HVX runtimes)** — Study the pattern: offline Python/C weight packer → flat aligned binary file → <1,000-line zero-dependency C runtime → incremental replacement of hot matmul/attention/recurrence loops with target SIMD/matrix kernels.

---

## 3. Key Transferable Lessons Across All Case Studies

1. **Co-design the file format with the kernel:** Generic `.safetensors`/`.gguf` layouts force runtime shuffling or scattered reads. Repacking weights into contiguous per-expert 4 KB-aligned blocks + SIMD-interleaved nibbles unlocks both UFS/NVMe speed and register-level peak throughput.
2. **Prefill and Decode are two different engines sharing one weight file:** Optimizing only decode leaves TTFT awful; optimizing only prefill leaves generation sluggish. Design dedicated GEMM/chunked-scan/expert-batched paths for prefill and dedicated GEMV/rank-1/prefetch paths for decode.
3. **Control the OS cache explicitly:** Under tight mobile RAM caps, leaving caching to `mmap` hands memory-pressure control to the OS page cache and invites LMK kills. Explicit `O_DIRECT` + bounded userspace LRU gives deterministic RAM bounds.
