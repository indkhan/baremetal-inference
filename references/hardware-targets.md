# Hardware Target Bare-Metal Playbooks

Use this guide after running `scripts/probe.py` to match your target device to the right SDKs, memory hierarchy, cross-compilation loop, and bare-metal optimization levers.

---

## 1. Android / Mobile SoCs (Snapdragon, MediaTek, Google Tensor, ARMv9, UFS)

### Host-to-Target Development Loop
Almost all mobile bare-metal work is cross-compiled on the host and executed via `adb`:
1. Probe target: `python3 <SKILL_DIR>/scripts/probe.py --adb --out inference-lab/hardware.json` (pass `--adb <serial>` if multiple devices are connected).
2. Locate toolchains on host: Android NDK (`$ANDROID_NDK_HOME`, `aarch64-linux-android34-clang`), vendor NPU SDKs (`$HEXAGON_SDK_ROOT`, `$QNN_SDK_ROOT`, NeuroPilot, NNAPI/LiteRT), or Vulkan/OpenCL headers.
3. Push static/self-contained binaries and packed weights to `/data/local/tmp/infer/` (executable, no root needed):
   - `adb push build/engine /data/local/tmp/infer/`
   - `adb shell chmod +x /data/local/tmp/infer/engine`
   - `adb shell /data/local/tmp/infer/engine ...`
4. Measure **real** Android memory: `adb shell cat /proc/<pid>/status` (`VmRSS`, `VmHWM`), `dumpsys meminfo <pid>`, `/proc/meminfo` (`MemAvailable`, `Cached`, `SwapFree`), and `/proc/<pid>/io` (`read_bytes`).
5. Monitor thermals: `/sys/class/thermal/thermal_zone*/temp` (if readable) and test sustained runs (60s+) to catch thermal throttling.

### Compute Units & Real Access Paths
- **Qualcomm Hexagon NPU (HVX vector + HMX matrix + VTCM on-chip SRAM):**
  - Check `/dev/adsprpc-smd` or `/dev/cdsprpc` (FastRPC nodes) and vendor libs (`/vendor/lib64/libcdsprpc.so`, `*Qnn*`, `*Htp*`).
  - **Highest bare-metal ceiling:** Hexagon SDK (`hexagon-clang`) compiling a custom CDSP `.so` skel using **HVX** (128-byte SIMD), **HMX** (INT8/FP16 matrix engine), **VTCM** (4–8 MB on-chip SRAM for fused blocks), and DMA (`l2fetch`/user-DMA) over FastRPC + zero-copy RPCMEM/ION shared buffers.
  - **Higher-level fallback:** Qualcomm QNN / Genie / HTP backend (easier graph compilation, less flexibility for novel ops or storage streaming).
  - Respect device unsigned/signed PD security policies — use documented SDK flows only.
- **MediaTek APU / Google Tensor Edge TPU / Other Mobile NPUs:**
  - MediaTek Dimensity SoCs expose APU acceleration via NeuroPilot SDK / TFLite delegates / Neuron Runtime; Google Tensor exposes Edge TPU via NNAPI / LiteRT delegates. Check vendor `/vendor/lib64` libraries and supported static-shape INT8/INT4 ops; fall back to Vulkan/OpenCL or CPU for unsupported dynamic/recurrent ops.
- **Adreno / Mali / Immortalis Mobile GPUs:**
  - OpenCL (`/vendor/lib64/libOpenCL.so`) or Vulkan Compute (`libvulkan.so`, subgroup ops, `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`, `VK_KHR_cooperative_matrix`).
  - Batch multiple ops per command buffer (or use persistent/indirect dispatch) to amortize mobile driver submission latency.
- **ARMv9 CPU (big.LITTLE / Prime + Performance + Efficiency cores):**
  - Check `/proc/cpuinfo` `Features`: `asimd`, `asimddp` (`sdot`/`udot`), `i8mm` (`smmla`/`ummla`), `bf16`, `fp16` (`asimdhp`), `sve`/`sve2`, `sme`.
  - Compile with only ISA features verified on target.
  - Pin barrier-synchronized matmul workers to **Prime + Performance cores** (`sched_setaffinity`) — or use fine-grained work-stealing if mixing core classes so slow cores do not stall barriers.
- **UFS 3.1 / 4.0 Storage Streaming:**
  - High-QD sequential/aligned reads on UFS 4.0 (~3–4 GB/s) enable on-demand streaming of cold MoE experts or lookup tables.
  - Use `O_DIRECT` + 4 KB/16 KB alignment + small async `pread`/`io_uring` pool to keep OS page cache flat and avoid Android LMK kills.

---

## 2. Apple Silicon (macOS / iOS — M-Series & A-Series)

- **Unified Memory:** CPU, GPU, and ANE share one high-bandwidth LPDDR pool. **Never double-count RAM and VRAM**, and respect OS headroom (`os_proc_available_memory()` on iOS; `sysctl hw.memsize` + `vm_stat` on macOS).
- **Metal Compute Shaders (MSL):**
  - Primary bare-metal GPU path. Use `simdgroup_matrix` (`8×8` FP16/BF16 MAC), threadgroup memory tiling, register-level quantized unpacking, and fused RMSNorm/RoPE/activation kernels.
  - Batch an entire token's dispatches into **one `MTLCommandBuffer`** (or indirect command buffers) to minimize submission latency.
- **Apple Neural Engine (ANE / CoreML):**
  - Accessible via CoreML (`.mlpackage`) and `coremltools` with palettization/INT4/INT8/FP16 weights. Ideal for static-shape vision/ASR/diffusion encoders, embeddings, and fixed-chunk prefill where sustained power efficiency matters. Watch for silent CPU fallbacks on unsupported ops (inspect CoreML compute plan!).
- **CPU / AMX / SME:**
  - Check `sysctl hw.optional.arm` (`FEAT_DotProd`, `FEAT_I8MM`, `FEAT_BF16`, `FEAT_SME`). Accelerate/BNNS taps AMX; custom C/NEON handles glue, routing, and tokenization with zero GPU sync overhead.
- **Storage Streaming:**
  - Use `fcntl(fd, F_NOCACHE, 1)` + aligned `pread`/`dispatch_io` (or controlled `mmap` + `madvise(MADV_DONTNEED)`) when streaming cold weights on memory-constrained Macs/iPhones.

---

## 3. Discrete & Integrated GPUs (NVIDIA CUDA, AMD ROCm/HIP, Vulkan) & Hybrid Laptops

- **NVIDIA (CUDA / PTX):**
  - **Decode (low-batch GEMV):** weight-bandwidth bound — maximize L2 residency, use 128-bit vectorized loads (`ld.global.v4.u32`), warp reductions (`__shfl_down_sync`), `dp4a` / in-register dequant, and **CUDA Graphs** (`cudaGraphLaunch`) to eliminate host launch overhead across deep layer stacks.
  - **Prefill / High-Batch (GEMM):** Tensor Core `mma.sync` / `wgmma`, `cp.async` / TMA double-buffered shared-memory pipelines, FlashAttention / chunked linear-attention scans.
  - **Driver-only PTX JIT:** NVIDIA drivers ship the CUDA Driver API (`libcuda.so` / `nvcuda.dll`) even when the full CUDA Toolkit is absent, enabling PTX microbenchmarks and driver-API runtimes.
  - Profile with `nsys` (timeline/gaps) and `ncu` (achieved DRAM %, occupancy, stalls).
- **AMD (ROCm / HIP):**
  - Mind Wavefront64 (CDNA) vs Wavefront32 (RDNA); check `rocminfo` for `gfx` arch, MFMA/WMMA support, and LDS bank conflicts. Use HIP Graphs to cut launch latency.
- **Cross-Vendor Vulkan Compute:**
  - Single portable native path across Intel iGPU/Arc, AMD RDNA, Qualcomm Adreno, and ARM Mali. Query subgroup size, `shaderInt8`, `shaderFloat16`, `storageBuffer8BitAccess`, and `VK_KHR_cooperative_matrix`.
- **Small-VRAM Hybrid Laptops & Windows WDDM Pitfalls:**
  - Treat memory as a **3-tier hierarchy**: (1) **VRAM** for hot dense core + KV/recurrent states + dynamic GPU expert cache; (2) **Host RAM** for warm offloaded weights while preserving multitasking OS headroom; (3) **NVMe SSD** via unbuffered I/O (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`) + bounded userspace cache for cold lookup tables so OS page cache stays flat.
  - **WDDM VRAM budgeting & spill cliff:** On Windows WDDM, `cuMemGetInfo()` deducts a large shadow reservation compared to physical NVML VRAM (`nvmlDeviceGetMemoryInfo`), while over-allocating close to physical VRAM triggers silent paging into PCIe Shared System Memory (massive decode cliff). Always measure the exact spill knee on target, reserve a calibrated DWM cushion, dynamically resize/trim CUDA memory pools (`cuMemPoolTrimTo`) when KV grows, and keep prefill scratch two-tier (small permanent scratch for short prompts, burst scratch only for long prompts).
  - **Windows host RAM citizenship:** `madvise` is a no-op on Windows; bound RSS with `SetProcessWorkingSetSizeEx(..., QUOTA_LIMITS_HARDWS_MAX_ENABLE)`. Do not `VirtualUnlock` hot weights (evicts active pages), and keep async `PrefetchVirtualMemory` active whenever the working-set cap is smaller than the offloaded file.
  - **Windows PCIe zero-copy (`cuMemHostRegister`):** Adjacent memory-mapped tensors share 4 KB pages — merge spans on 4 KB boundaries before registering, and benchmark whether PCIe DMA actually beats native CPU SIMD decode before enabling it for decode.

---

## 4. PC NPUs (Intel Core Ultra, AMD Ryzen AI, Snapdragon X)

- **Intel NPU (OpenVINO / Level Zero):** Best for INT4/INT8/FP16 static-shape models (embeddings, vision, Whisper encoders, small LLMs via OpenVINO GenAI). Watch host↔NPU copy overhead and dynamic-shape recompilation.
- **AMD XDNA / Ryzen AI (Vitis AI / ONNX Runtime / DirectML):** Targets AIE tile arrays with INT8/BF16/W4A16; compile static graphs ahead of time and verify NPU utilization vs silent CPU fallback.
- **Snapdragon X (Qualcomm QNN / DirectML / Hexagon HTP):** Shares Hexagon HTP architecture with mobile Snapdragon SoCs — static-shape INT4/INT8 graphs shine on NPU; use OpenCL/Vulkan/Adreno or ARM64 CPU (`dotprod`/`i8mm`) for dynamic or custom ops.

---

## 5. x86 / ARM / RISC-V CPUs & Heterogeneous Cores

- **x86-64:** Probe exact ISA flags (`avx2`, `fma`, `f16c`, `avxvnni`, `avx512f`, `avx512_vnni`, `avx512_bf16`, `amx_int8`, `amx_bf16`). Note that consumer Intel hybrid CPUs often ship **256-bit VEX `avxvnni` WITHOUT AVX-512** — gate VEX `avxvnni` independently of `avx512vnni`.
- **Hybrid P+E / big.LITTLE microarchitecture traps:** Microbenchmark hot inner kernels on **each core class separately**! Instructions like `vpgatherqq` or GPR→XMM inserts (`vpinsrq`) can run `2–4×` slower on efficiency cores and stall entire thread pools. Prefer pure-vector loads, L1d-resident tables, small dynamic work-stealing chunks (never static-split barriers across asymmetric cores), and isolate GPU/I/O host threads from compute cores.
- **Multi-socket / NUMA servers (EPYC, Xeon, Grace):** Respect NUMA locality (`numactl`, first-touch allocation, or per-socket weight sharding) — cross-socket traffic slashes decode bandwidth.
- **ARM Servers / SBCs (Graviton, Raspberry Pi, Jetson):** Check `dotprod`, `i8mm`, `sve`/`sve2`, `bf16`, `fp16`. On unified-memory Jetson boards, avoid redundant host↔device copies and cache-coherency flushes.
- **RISC-V:** Check `rvv` (`v` extension) vector length (`vlenb`) and write vector-length-agnostic intrinsics.

---

## 6. Microcontrollers & Ultra-Constrained Edge (Cortex-M, RISC-V MCU, Ethos-U)

- **Memory model:** No virtual memory, no OS page cache, strict separation of **Flash (read-only weights, XIP)** and **SRAM (tens of KB to a few MB for activations/arena)**.
- **Execution stack:** CMSIS-NN (Cortex-M SIMD / Helium MVE), ARM Ethos-U NPU (Vela offline compiler), TFLite Micro, or custom zero-malloc C with statically planned tensor-lifetime arenas.
- **Optimization levers:** INT8/INT4/binary quantization, fused Conv+BN+ReLU / depthwise-separable kernels, SRAM ping-pong buffering from Flash/PSRAM, and exact cycle-counter profiling (`DWT->CYCCNT`).

---

## 7. Browser / WebGPU

- **Constraints:** `maxStorageBufferBindingSize` / `maxBufferSize` limits (often 128 MB–4 GB), WGSL lacks native 64-bit ints and some packed types, and browser tabs enforce strict RAM limits.
- **Optimization levers:** Split large weight tensors across multiple storage buffers, use WGSL `f16` + subgroup ops (`enable subgroups`) where supported, pack quantized blocks into `vec4<u32>` loads, minimize CPU↔GPU readbacks (`mapAsync`), and stream/cache weight shards via OPFS/IndexedDB.

---

## 8. Multi-GPU & Multi-Node Servers

- **Topology first:** Probe interconnect bandwidth (`nvidia-smi topo -m`, NVLink/NVSwitch vs PCIe Gen4/Gen5 switches, RDMA/InfiniBand vs Ethernet, NUMA affinity of each NIC/GPU).
- **Parallelism selection:**
  - **Data Parallelism (DP):** Best when model fits on 1 GPU (zero inter-GPU communication).
  - **Tensor Parallelism (TP):** Splits each layer across GPUs for lower single-request latency; requires high-bandwidth NVLink/NVSwitch (AllReduce every layer stalls over PCIe!).
  - **Pipeline Parallelism (PP):** Low communication volume (activations at stage boundaries); good over PCIe/network for throughput, watch pipeline bubbles.
  - **Expert Parallelism (EP):** Shards MoE experts across GPUs with All-to-All dispatch/combine; overlap communication with shared-expert/attention compute.
- **Serving metrics:** Optimize **goodput** (tokens/s/GPU and $/1M tokens under explicit TTFT + ITL p95 SLOs) via continuous batching, paged KV, chunked prefill, FP8/INT4 Tensor Core kernels, and prefix caching.
