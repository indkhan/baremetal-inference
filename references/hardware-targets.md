# Hardware Target Bare-Metal Playbooks

Use this guide after running `scripts/probe.py` to match your target device to the right SDKs, memory hierarchy, cross-compilation loop, and bare-metal optimization levers.

---

## 1. Android / Mobile SoCs (Snapdragon Hexagon + Adreno + ARMv9 + UFS)

### Host-to-Target Development Loop
Almost all mobile bare-metal work is cross-compiled on the host and executed via `adb`:
1. Probe target: `python scripts/probe.py --adb --out inference-lab/hardware.json`
2. Locate toolchains on host: Android NDK (`$ANDROID_NDK_HOME`, `aarch64-linux-android34-clang`), Qualcomm Hexagon SDK / QNN SDK (`$HEXAGON_SDK_ROOT`, `$QNN_SDK_ROOT`) if present, or Vulkan/OpenCL headers.
3. Push static/self-contained binaries and packed weights to `/data/local/tmp/infer/` (executable, no root needed):
   - `adb push build/engine /data/local/tmp/infer/`
   - `adb shell chmod +x /data/local/tmp/infer/engine`
   - `adb shell /data/local/tmp/infer/engine ...`
4. Measure **real** Android memory: `adb shell cat /proc/<pid>/status` (`VmRSS`, `VmHWM`), `dumpsys meminfo <pid>`, `/proc/meminfo` (`MemAvailable`, `Cached`, `SwapFree`), and `/proc/<pid>/io` (`read_bytes`).
5. Monitor thermals: `/sys/class/thermal/thermal_zone*/temp` (if readable) and watch for sustained tok/s drop after 30–60s of thermal throttling.

### Compute Units & Real Access Paths
- **Qualcomm Hexagon NPU (HVX vector + HMX matrix + VTCM on-chip SRAM):**
  - Check `/dev/adsprpc-smd` or `/dev/cdsprpc` (FastRPC nodes) and vendor libs (`/vendor/lib64/libcdsprpc.so`).
  - **Highest bare-metal ceiling:** Hexagon SDK (`hexagon-clang`) compiling a custom CDSP `.so` skel using **HVX** (128-byte SIMD vectors), **HMX** (matrix engine for INT8/FP16 GEMM), **VTCM** (4–8 MB ultra-fast on-chip SRAM for fused MoE/attention tiles), and **DMA (`l2fetch` / user-DMA)** over FastRPC + zero-copy RPCMEM/ION shared buffers.
  - **Higher-level fallback:** Qualcomm QNN / Genie / HTP backend (easier graph compile, less control over custom ops like Gated DeltaNet or UFS streaming).
  - Always check Hexagon unsigned/signed PD requirements on the specific device — never bypass device security/signing; use documented FastRPC/SDK unsigned PD or authorized test signing flows where supported by the device.
- **Adreno / Mali / Immortalis GPU:**
  - OpenCL (`/vendor/lib64/libOpenCL.so`) or Vulkan Compute (`libvulkan.so`, subgroup ops, `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`, `VK_KHR_cooperative_matrix`).
  - Great for FP16/Q4 GEMV/GEMM when NPU SDK is unavailable; watch out for command-buffer submission overhead (batch multiple ops per command buffer / use persistent kernels or indirect dispatch).
- **ARMv9 CPU (Cortex-X / Oryon + Prime/Performance cores):**
  - Check `/proc/cpuinfo` `Features`: `asimd`, `asimddp` (`sdot`/`udot`), `i8mm` (`smmla`/`ummla`), `bf16`, `fp16` (`asimdhp`), `sve`/`sve2`, `sme`.
  - Compile with exact `-mcpu=...` or `-march=armv8.6-a+dotprod+i8mm+fp16+bf16` (only flags confirmed in `/proc/cpuinfo`!).
  - Pin worker threads to **Prime + Performance cores only** (`sched_setaffinity`) — letting E-cores join a barrier-synchronized matmul cuts throughput by 2–4×!
  - Use KleidiAI-style repacked 4-bit/8-bit matmul kernels when targeting CPU.
- **UFS 3.1 / 4.0 Storage Streaming:**
  - UFS 4.0 delivers ~3–4 GB/s sequential and high-QD random reads, making on-demand Engram table or sparse MoE expert streaming viable (e.g., 10–50 MB/token takes only ~3–15 ms if overlapped!).
  - Use `O_DIRECT` + 4 KB/16 KB alignment + small async thread pool (`pread` / `io_uring`) to keep OS page cache flat and prevent Android LMK kills.

---

## 2. Apple Silicon (macOS / iOS — M-Series & A-Series)

- **Unified Memory:** CPU and GPU share one high-bandwidth LPDDR pool (100–800 GB/s). **Never double-count RAM and VRAM**, and leave OS headroom (`os_proc_available_memory()` on iOS; `sysctl hw.memsize` + `vm_stat` on macOS).
- **Metal Compute Shaders (MSL):**
  - Primary bare-metal engine path on Apple Silicon. Use `simdgroup_matrix` (`8×8` FP16/BF16 multiply-accumulate), threadgroup memory tiling, quantized weight unpacking in registers (Q4/Q3/Q2/Q8), and fused RMSNorm/RoPE/SwiGLU kernels.
  - Batch an entire token's dispatches into **one `MTLCommandBuffer`** (or indirect command buffers) to avoid per-op submission latency.
- **CPU / AMX / SME:**
  - Check `sysctl hw.optional.arm` (`FEAT_DotProd`, `FEAT_I8MM`, `FEAT_BF16`, `FEAT_SME`). Apple's Accelerate/BNNS taps AMX; custom C/NEON handles glue, routing, and tokenization with zero Metal sync overhead.
- **Storage Streaming on Apple Silicon:**
  - Apple NVMe SSDs hit 3–7 GB/s. Use `fcntl(fd, F_NOCACHE, 1)` + aligned `pread` / `dispatch_io` (or careful `mmap` + `madvise(MADV_DONTNEED)`) when streaming cold MoE experts on low-RAM Macs/iPhones (see `Swiftlet` in `references/case-studies.md`).

---

## 3. Discrete & Integrated GPUs (NVIDIA CUDA, AMD ROCm/HIP, Intel/Cross-Vendor Vulkan)

- **NVIDIA (CUDA / PTX):**
  - Decode (M=1): weight-bandwidth bound — maximize L2 residency, use vectorized 128-bit loads (`ld.global.v4.u32`), warp-level reductions (`__shfl_down_sync`), `dp4a` / dequant-in-register, CUDA Graphs (`cudaGraphLaunch`) to eliminate host launch overhead (~3–5 µs/kernel adds up over 40 layers!).
  - Prefill (M>1): Tensor Core `mma.sync` / `wgmma`, `cp.async` double-buffered shared-memory pipeline, FlashAttention / chunked DeltaNet.
  - Profile with `nsys` (timeline/gaps) and `ncu` (achieved DRAM %, occupancy, stall reasons).
- **AMD (ROCm / HIP):**
  - Wavefront64 (CDNA) vs Wavefront32 (RDNA); check `rocminfo` for `gfx` arch, MFMA/WMMA support, and LDS (64 KB) bank conflicts. Use HIP Graphs to cut launch latency.
- **Cross-Vendor Vulkan Compute:**
  - Ideal when targeting Intel iGPU, AMD RDNA on Windows/Linux, Qualcomm Adreno, or Mali from one C/C++ codebase. Query subgroup size, `shaderInt8`, `shaderFloat16`, `storageBuffer8BitAccess`, and `VK_KHR_cooperative_matrix`.

---

## 4. x86 / ARM / RISC-V CPUs & Embedded Linux

- **x86-64:** Probe exact flags (`avx2`, `fma`, `f16c`, `avx512f`, `avx512_vnni`, `avx512_bf16`, `amx_int8`, `amx_bf16`).
  - Use AVX-512 VNNI (`vpdpbusd`) or AVX2 (`vpmaddubsw`) with block-packed Q4/Q8 weights; tile K/N loops for L1d (32–48 KB) and L2 (512 KB–2 MB).
  - Multi-socket / chiplet CPUs (EPYC, Xeon): respect **NUMA** (`numactl --interleave=all` or NUMA-local weight sharding per socket) — cross-socket memory traffic destroys decode tok/s!
- **ARM Servers / SBCs (Graviton, Grace, Raspberry Pi, Jetson):**
  - Check `dotprod`, `i8mm`, `sve`, `bf16`, `fp16`. On Jetson (unified CPU+CUDA memory), use pinned zero-copy unified buffers (`cudaHostAllocMapped`) carefully and avoid coherent cache-flushing overhead.
- **RISC-V:** Check `rvv` (`v` extension) vector length (`vlenb`); use vector-length-agnostic RVV intrinsics for quantized dot products.
