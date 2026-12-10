# Benchmark Case Study: Qwen4-35B-A3B on a 16 GB Windows Laptop

> **Interactive HTML Report:** Open [`index.html`](index.html) directly in any browser (zero external dependencies) for charts, progressions, and preset comparisons.  
> **Raw Ledger & Milestone Telemetry:** [`experiments.jsonl`](experiments.jsonl) · [`results/`](results/)

This benchmark documents an end-to-end run of the [`baremetal-inference`](../../SKILL.md) skill targeting **`Qwen/Qwen4-35B-A3B`** (`35B` total / `~3B` active sparse MoE + `10.73 GiB` Engram/PLE lookup table + hybrid Gated DeltaNet & QSA sparse attention + native MTP draft head) at **about 60K measured context** on a consumer **16 GB RAM / 6 GB VRAM Windows 11 laptop** (`Intel Core i5-12450HX` + `RTX 3050 6 GB` + `Micron NVMe`).

The ledger contains 31 experiments. E030 recorded 20.68 tok/s on 60K prose, 29.53 tok/s on the 20-tool suite, and 5,760 MiB peak VRAM. It passed the case study's 14 functional gates, including the MSVC-compiled C oracle.

## 1. Measured Results

| Workload | E001 llama.cpp reference | E024 fast | E030 fast |
|---|---:|---:|---:|
| Long-context decode | 3.56 tok/s, 41-token needle recall at 13.5K | 18.35 tok/s, 60K prose | 20.68 tok/s, 220-token prose at 60.5K |
| Assistant decode | 4.80 tok/s, C coding prompt | 29.59 tok/s average, 20-tool suite | 29.53 tok/s average, 20-tool suite (33.83 peak) |
| Cold prefill | 51.83 tok/s at 13.5K | 272.65 tok/s at 60.3K | 251.73 tok/s at 60.3K |
| Warm prefix TTFT | 6.15 s at 13.6K | 2.30 s at about 60K | 2.16 s at 60.4K |
| Peak VRAM | 5,105 MiB | 5,728 MiB | 5,760 MiB |

E001 provides historical context with different workloads and prompt lengths. On the 60K prose task, E030 measured **12.7% higher decode throughput** than E024. E030's **110.9×** is its own cold-to-warm TTFT ratio (239.71 s for the cold turn and 2.16 s for the cached follow-up). The two turns use different prompts.

### Audit and reproduction status

The case study reports three audit rounds and a concluding `HIT_CEILING` verdict. E030 carries that verdict as a ledger annotation. Running `python scripts/record_experiment.py --check-ceiling benchmarks/qwen4-35b-laptop/experiments.jsonl` from the repository root fails because the published ledger contains no formal audit record.

The ledger includes runtime revision labels and launch commands, and the results directory contains milestone telemetry. Reproducing the benchmark requires the matching runtime source and patches, weights, eval harness and inputs, and target access. Formal verification of the reported audit requires the original audit artifacts and supporting evidence.

---

## 2. Measured Hardware Ceilings ([`results/hardware_ceilings.json`](results/hardware_ceilings.json))

- **CPU:** Intel Core i5-12450HX (Alder Lake HX, `4P + 4E`; `avx2`, `fma`, `f16c`, `bmi2`, **256-bit VEX `avxvnni`**, **no AVX-512**).
  - Measured DDR5 Read BW: `39.42 GB/s` (4P-phys), `42.01 GB/s` (4P-SMT), **`45.13 GB/s` (8 phys `4P+4E`)**, `37.32 GB/s` (all 12 logical = `-17.3%`).
  - Measured Quantized Kernel Roofline (`768×2048` streaming): `IQ2_XXS` compute-bound on LUTs (`9.3 GB/s` before E-core fix), **`Q2_K` LUT-free AVX-VNNI hits `21.72 GB/s` (`1.84×` faster despite being 27% larger)**.
  - **Gracemont E-Core Microarchitecture Cliff:** `_mm256_set_epi64x` (`vpinsrq`) and `_mm256_i32gather_epi64` (`vpgatherqq`) stalled E-cores to `0.25–0.38 GB/s`; pure-integer XMM `load4_u64` + L1d `SC_I16` + dual accumulators lifted E-cores **`2.95×`** and `4P+3E` **`+18.4%`** (0-ULP bit-exact).
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop (`sm_86`, `6,003 MiB` usable GDDR6, `~145 GB/s` P0 spec / `90.0 GB/s` P3 idle; Windows WDDM spill cliff `~5,790 MiB`).
- **Host RAM:** `16,092 MB` DDR5 total (`~8.6 GB` multitasking headroom).
- **NVMe SSD:** Micron `MTFDKCD1T0QFM` (`0.795 GB/s` seq 4 MB, `0.893 GB/s` QD4 peak, `78.9 µs` 4 KB QD1).

---

## 3. Key Engineering Breakthroughs Across 5 Rounds & 3 Independent Audits

1. **Unbuffered Cold-Table Streaming (`FILE_FLAG_NO_BUFFERING` QD=8 + 64 MB Cache):** Cut `10.73 GiB` Engram/PLE reads from `374 ms → 5.8 ms` (`64×` faster) with zero Windows page-cache pollution.
2. **Asymmetric Layer-7 Model Co-Design (`Laptop-v3-q2k`, `11.36 GiB`, ALL 256 Experts Intact):** Preserved `801/912` tensors verbatim (boundary layers `L00–01`, `L38–39`, all DeltaNet/QSA/shared/embeddings/PLE), quantized interior `gate/up` to `IQ2_XXS` (maximizing GPU expert cache capacity) and `down` to LUT-free `Q2_K` (`1.84×` faster CPU miss decode). Beat unpruned all-`Q2_K` (`12.62 GiB`) by `+20%` decode and `+34%` prefill.
3. **Alder Lake `AVX-VNNI` + Gracemont E-Core `load4_u64` + `4P+3E` Pinning + `dot2`/`dot3` Verify:** Eliminated 80 redundant thread-pool barriers/step, batched Windows `PrefetchVirtualMemory` into 1 syscall/layer on E-core 11, and eliminated Gracemont `vpinsrq`/`vpgatherqq` stalls (`2.95×` faster E-cores, `2.15×` faster than 11T SMT in live MoE decode).
4. **NVML Physical VRAM Reclamation + Zero-Loss Static Buffer Pruning + Two-Tier Dynamic Prefill:** Bypassed WDDM's `~850 MiB` `cuMemGetInfo()` shadow deduction via `nvml.dll` (`608 MiB` calibrated cushion), made `Qsa::pool` dynamic (`-155 MiB`), moved single-slot DeltaNet backups to device-mapped pinned host RAM (`-62.8 MiB`), gated unused `QsaBufs::sel` (`-16.7 MiB`), and paired `kv0=4096` + `base_chunk=1024` / `burst=2048` prefill scratch (`3.7×` faster 20-tool TTFT, **`2,974` GPU experts at 4K / `2,296` at 60K = `65.4%` hit rate**, zero WDDM spill).
5. **Reported Three-Round Audit (`R1 → R2 → R3 VERDICT: HIT_CEILING`):**
   - **Audit R1 (`CONTINUE_LOOP`):** Identified `953 MiB` unused physical GDDR6 under WDDM, `28.9s` short-prompt TTFT from `kv0=512` cache teardowns, slow single-E-core ring `memcpy`, `--kv turbo3` parity bug, and regex C oracle shortcut → drove Round 4 (`+3.7×` tool TTFT, `+582` GPU experts, real MSVC-compiled 12-test C oracle).
   - **Audit R2 (`CONTINUE_LOOP`):** Identified `~235 MiB` static VRAM waste, E-core `vpinsrq`/`vpgatherqq` stall, `E025` `5,888 MiB` WDDM spill, and eval gate precedence bug → drove Round 5 (`+12.7%` 60K sustained prose, `2,974` / `2,296` GPU experts, `65.4%` hit rate, zero spill).
   - **Audit R3 (`VERDICT: HIT_CEILING`):** The reported verdict found no further lossless within-stack gain of at least 10% under the tested budgets.

---

## 4. Rejected / Abandoned Experiments (Scientific Honesty)

| Experiment | Measured Speed | Why Rejected |
|---|---|---|
| **`E014` `Laptop-v4-AllQ2K-REAP192`** | `323.9 tok/s` 60K prefill, `23.0 tok/s` prose | **Failed coding oracle & 3/4 coding tools** — double-quantizing `gate/up` to `Q2_K` degraded bit-level logic. |
| **`E015` `Laptop-v3-q2k-REAP192`** | `329.6 tok/s` 60K prefill, `28.9 tok/s` 20-tool | **Failed `edit_file_exact` & stumbled C oracle** — 2-bit + 25% pruning compounded coding errors. |
| **`E016` `UD-Q2_K_XL-REAP192`** | `170.3 tok/s` prefill, **`100.0%` short Top-5 logit parity** | **Still failed `edit_file_exact`, `multiturn_assistant`, & C off-by-one** — landmark proof that short logit probes miss MoE pruning regressions! |
| **`DFlash` Standalone Draft (`229 MB`)** | `36.5 → 13.1 tok/s` (`-64%`) | Stole `+558 MB` VRAM (`-623` GPU experts) at only `25–32%` accept vs `80–95%` native MTP-3. |
| **Unpruned `Laptop-v4-AllQ2K` (`12.62 GiB`)** | `-17%` decode / `-25%` prefill vs `v3` | Lost `323` GPU experts and hit 16 GB RAM Belady cliff. |
| **`STRATA_WIN_PREFETCH=0` (`E017`) / `VirtualUnlock` (`E006`)** | `-15%` to `-30%` decode | Synchronous 4 KB NVMe faults / premature page eviction under 6.6 GB WS cap. |
| **`HTOD_POOL >= 192 KiB` on `[0,2,4,6]` (`E026`)** | `-22%` prefill / `-25%` decode | Thread-pool wakeup on 264 KiB expert copies + collision with MoE worker cores (fixed in `E030` via `>= 1 MiB` on `[1,3,5,7]`). |
| **`E022`/`E023`/`E025` (`cushion=288–448` spilling `>5,790 MiB`)** | `-15%` to `-26%` 60K prose | Crossed Windows WDDM shared-RAM spill cliff (fixed via `cushion=608 MiB` in `E030`). |

---

## 5. Presets and Measured Workloads

| Preset | Model Weights | VRAM / RAM Cap | 20-Tool Avg (Peak) | 60K Prose | 60K Prefill | Intended Use |
|---|---|---|---:|---:|---:|---|
| **`fast` (Default, `E030`)** | `Laptop-v3-q2k` (`11.36 GiB`, ALL 256 experts) | `5,760 MiB` / `6,656 MB` | **`29.53` (`33.83`)** | **`20.68 tok/s`** | **`251.73`** | Daily coding + 20-tool assistant alongside IDE/MCP/vector DB |
| **`quality` (`E012`)** | Unmodified `UD-Q2_K_XL` (`15.05 GiB`, 3–4 bit) | `5,126 MiB` / `6,656 MB` | `16.04` (`18.53`) | `12.61 tok/s` | `135.8` | Maximum unmodified coding fidelity |
| **`turbo` (`E010`)** | `Laptop-v3-q2k` + `--tail-skip 6` | `5,126 MiB` / `6,656 MB` | `28.18` (`38.1`, `53.2` bench) | `18.43 tok/s` | `239.1` | Fast exploratory drafts / boilerplate generation |
| **`dedicated` (`E020`/`E028`)** | `Laptop-v3-q2k` (`7.5–10 GB` WS cap) | `5,050–5,652 MiB` / `7,680 MB` | **`30.9–32.6` (`35.1`)** | `19.2–20.7 tok/s` | **`265–287.6`** | Overnight / closed-apps dedicated agent runs |
| **`ultra-ctx`** | `Laptop-v3-q2k` (`256K` dynamic context) | Dynamic `turbo4` KV | — | — | — | Whole-repo / massive document ingestion up to 256K |
