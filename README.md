# `baremetal-inference` (`v0.5.0`)

An open-ended, hardware-agnostic, model-agnostic **AI coding-agent skill** for pushing **any AI model** (LLMs, sparse MoEs, ASR, TTS, vision/VLMs, diffusion, embeddings, tiny models) to the **physical roofline of any real hardware target** (phones/mobile NPUs, SBCs, microcontrollers, laptops, workstations, WebGPU, or multi-GPU servers) — with an **autonomous adversarial Auditor loop** that keeps optimizing until independent verification emits **`VERDICT: HIT_CEILING`**.

---

## Featured Verified Benchmark Showcase

To show what the skill achieves end-to-end on real consumer hardware, this repo includes a complete, verified benchmark report running **`Qwen/Qwen4-35B-A3B`** (`35B` MoE + `10.73 GiB` Engram table) at **60K–128K context** on a **16 GB RAM / 6 GB VRAM Windows 11 laptop** (`i5-12450HX` + `RTX 3050 6 GB` + `0.89 GB/s NVMe`):

- **Interactive Editorial Report:** [`benchmarks/qwen4-35b-laptop/index.html`](benchmarks/qwen4-35b-laptop/index.html) *(open directly in any browser — zero external CDNs)*
- **Animated Demo Video & GIF:** [`benchmarks/qwen4-35b-laptop/benchmark-demo.mp4`](benchmarks/qwen4-35b-laptop/benchmark-demo.mp4) · [`benchmarks/qwen4-35b-laptop/benchmark-demo.gif`](benchmarks/qwen4-35b-laptop/benchmark-demo.gif) · [`benchmarks/qwen4-35b-laptop/benchmark-card.png`](benchmarks/qwen4-35b-laptop/benchmark-card.png)
- **Full Markdown Report & Ledger:** [`benchmarks/qwen4-35b-laptop/report.md`](benchmarks/qwen4-35b-laptop/report.md) · [`experiments.jsonl`](benchmarks/qwen4-35b-laptop/experiments.jsonl) · [`results/`](benchmarks/qwen4-35b-laptop/results/)

![Qwen4-35B-A3B on a 16 GB Laptop — Benchmark Progression](benchmarks/qwen4-35b-laptop/benchmark-card.png)

| Metric (Populated 60,268-tok Context) | Baseline `llama.cpp` (`E001`, 13.5K) | Audited Champion (`E030`, 60.3K) | Speedup |
|---|---:|---:|---:|
| **Sustained 60K Prose Decode** | `3.56 tok/s` | **`20.68 tok/s`** | **`5.81×`** *(at 4.5× ctx)* |
| **20-Tool Assistant Avg (Peak)** | `4.80 tok/s` | **`29.53 tok/s` (`33.8–35.3` peak)** | **`6.15–6.91×`** |
| **60K Cold Prefill** | `51.83 tok/s` | **`251.7–272.7 tok/s` (`296` peak)** | **`5.0–5.3×`** |
| **60K Warm Prefix TTFT** | `6,154 ms` | **`2,163 ms`** (`1,965 ms` in `E028`) | **`110.9×` prefix cache** |
| **Memory & Quality Gate** | `5,105 MiB` VRAM / 13.5K | **`5,760 MiB` VRAM (0 WDDM spill), `6,656 MB` WS cap, 14/14 pass (MSVC-compiled 12-test C oracle)** | **3-Round Auditor `HIT_CEILING`** |

---

## Install & Use With Any Agent Harness

`baremetal-inference` follows the portable [`SKILL.md`](SKILL.md) Agent Skills layout (zero runtime dependencies beyond Python 3.9+ standard library), so it works out of the box across every major coding-agent harness.

### Option A — Universal Skills CLI (Auto-Installs to Your Harness)
```bash
npx skills add indkhan/baremetal-inference
```

### Option B — Clone Directly Into Your Harness's Skills Folder

| Harness | Global Install Command | Project-Local Path |
|---|---|---|
| **Claude Code** | `git clone https://github.com/indkhan/baremetal-inference.git ~/.claude/skills/baremetal-inference` | `.claude/skills/baremetal-inference` |
| **OpenAI Codex CLI** | `git clone https://github.com/indkhan/baremetal-inference.git ~/.codex/skills/baremetal-inference` | `.agents/skills/baremetal-inference` |
| **Antigravity / Gemini CLI** | `git clone https://github.com/indkhan/baremetal-inference.git ~/.gemini/skills/baremetal-inference` | `.gemini/skills/baremetal-inference` |
| **OpenCode** | `git clone https://github.com/indkhan/baremetal-inference.git ~/.config/opencode/skills/baremetal-inference` | `.opencode/skills/baremetal-inference` |
| **Cursor** | `git clone https://github.com/indkhan/baremetal-inference.git ~/.cursor/skills/baremetal-inference` | `.cursor/skills/baremetal-inference` |

> **Using another agent or custom harness?** Clone the repo anywhere and tell your agent to read `SKILL.md` first — every script path (`<SKILL_DIR>/scripts/...`) and reference doc (`references/*.md`) is self-contained and relative.

### How to Prompt It
Once installed, just tell your agent **which model you want to run, on what device, and for what workload**:

- **Laptop LLM / Agentic Coding:**
  > *"Using the `baremetal-inference` skill, get `Qwen/Qwen4-35B-A3B` running as fast as possible on my 16 GB Windows laptop with 64K–128K context for coding and tool-calling while keeping Windows and my IDE responsive."*
- **Android Phone via ADB:**
  > *"Using `baremetal-inference`, optimize `<model>` for my connected Android phone over `adb` within a 6 GB RAM cap."*
- **Raspberry Pi / Jetson / Remote Linux Server via SSH:**
  > *"Using `baremetal-inference`, push `whisper-large-v3-turbo` to minimum latency and RTF on `user@my-server` via `--ssh`."*
- **Multi-GPU Serving:**
  > *"Using `baremetal-inference`, maximize concurrency goodput (tok/s/GPU) under p95 TTFT < 500 ms and ITL < 30 ms on this 4×GPU node."*

The agent will create an isolated `inference-lab/` workspace, lock immutable memory/quality budgets in `contract.json`, probe your real hardware, run commit-by-commit optimization rounds, verify every change with numerical + compiled functional oracles, and loop automatically with a fresh independent Auditor until `record_experiment.py --check-ceiling` verifies **`VERDICT: HIT_CEILING`**.

---

## Why This Skill Exists

Most coding agents stop after trying 2–3 CLI flags or declare a model "impossible" from raw parameter count alone. `baremetal-inference` replaces guesswork with a **closed, verifiable bare-metal engineering loop**:

1. **First-Principles Hardware & Byte-Class Audit:** Probes real CPU/GPU/NPU/RAM/VRAM/storage topology (`probe.py`), audits exact tensor byte classes and active bytes/token (`inspect_model.py`), and measures physical memory/compute/storage ceilings on target.
2. **Escalating Implementation Ladder:** Starts at the fastest viable baseline (Tier 1), then escalates through compiled kernel/runtime surgery (Tier 2), minimal zero-dependency native runtimes & packed formats (Tier 3), and model × hardware co-design (Layer 7) whenever real roofline headroom remains.
3. **Strict Programmatic Gates (`contract.json` + Oracles):** Every accepted experiment must pass numerical tensor oracles (`compare_tensors.py` with strict default tolerances), compiled/executed task gates (zero regex shortcuts), and immutable resource caps/floors enforced by `record_experiment.py`.
4. **Autonomous Adversarial Audit-Until-Ceiling Loop:** After each optimization round, spawns a **fresh independent read-only Auditor** (native subagent, headless CLI, or gated self-audit per `references/audit-loop.md`) using `assets/auditor-prompt.md`. The Auditor inspects raw code, raw benchmark JSONs, and git state, and emits a hashed `AUDIT_JSON` block (`CONTINUE_LOOP` / `HIT_CEILING` / `BLOCKED_EXTERNAL`). The agent keeps looping automatically until **`record_experiment.py --check-ceiling`** passes with zero open findings.

---

## Repository Structure

```text
baremetal-inference/
├── SKILL.md                          # Core portable skill prompt (v0.5.0, ~2.5k tokens)
├── README.md                         # Overview, multi-harness install guide, and benchmark highlights
├── references/
│   ├── audit-loop.md                 # Autonomous Auditor loop, spawning fallbacks, anti-gaming & resume protocol
│   ├── custom-engine-playbook.md     # 6-stage playbook for custom packed formats, SRAM/VTCM fusion & O_DIRECT runtimes
│   ├── hardware-targets.md           # Playbooks: Android/Mobile NPUs, Apple Silicon/ANE, CUDA/ROCm/Vulkan/WDDM, PC NPUs, CPUs, MCUs, WebGPU, Multi-GPU
│   ├── optimization-atlas.md         # Bottleneck → Technique map (MoE, DeltaNet/SSM, Dense, Multi-User Servers, ASR/TTS/Vision/Diffusion)
│   ├── validation.md                 # Golden tensor oracle, modality quality gates, measurement discipline
│   ├── workbench.md                  # Micro-roofline benchmarking, cross-compile loop & memory formulas
│   └── case-studies.md               # Verified & public bare-metal co-design case studies
├── scripts/                          # Zero-dependency Python 3 tools (std-lib only, optional numpy fast path)
│   ├── probe.py                      # Local + --adb Android + --ssh remote hardware/NPU/VRAM/power/toolchain probe
│   ├── inspect_model.py              # Zero-RAM header auditor (safetensors, GGUF, diffusers, MoE active bytes/tok, MLA/sliding-window KV)
│   ├── benchmark.py                  # Live 100ms telemetry wrapper (peak RSS, peak VRAM, min avail RAM, temp, P-states, power/RAPL, METRIC JSON)
│   ├── compare_tensors.py            # Oracle verifier (f32/f16/bf16/i32/i64, .npy, default strict thresholds, per-row top-k, directory checkpoint diff)
│   └── record_experiment.py          # Anti-gaming ledger (immutable contract.json budgets, --from-bench, --ingest-audit, --check-ceiling)
├── assets/
│   ├── auditor-prompt.md             # Verbatim independent Auditor prompt + AUDIT_JSON schema
│   ├── experiment-template.json      # Experiment record template
│   └── eval-cases.md                 # 12 behavioral evaluation tests (incl. MCU, Multi-GPU, Vision/Diffusion, Audit-Gaming)
└── benchmarks/
    └── qwen4-35b-laptop/             # Shareable Qwen4-35B-A3B laptop showcase (index.html, MP4/GIF/PNG, report.md, experiments.jsonl, milestone JSONs)
```

---

## Quick Script Usage

```bash
# 1. Probe hardware (local, Android via ADB, or remote Linux/SBC/server via SSH)
python3 scripts/probe.py --out inference-lab/hardware.json
python3 scripts/probe.py --adb --out inference-lab/hardware.json
python3 scripts/probe.py --ssh user@host --out inference-lab/hardware.json

# 2. Zero-RAM model tensor & active-bytes audit (safetensors / GGUF / diffusers / config.json)
python3 scripts/inspect_model.py /path/to/model --out inference-lab/model_audit.json

# 3. Benchmark with live 100ms peak VRAM / min avail RAM / peak RSS / GPU temp & power telemetry
python3 scripts/benchmark.py --warmup 1 --runs 5 --gpu --out inference-lab/results/e001.json -- <cmd>

# 4. Layer-by-layer golden tensor oracle verification (single file or checkpoint directory)
python3 scripts/compare_tensors.py inference-lab/oracle/ inference-lab/candidate/ --dtype f32

# 5. Record experiment, ingest independent Auditor verdict, and verify physical ceiling gate
python3 scripts/record_experiment.py rec.json inference-lab/experiments.jsonl --from-bench inference-lab/results/e001.json
python3 scripts/record_experiment.py --ingest-audit inference-lab/audits/round1.md inference-lab/experiments.jsonl
python3 scripts/record_experiment.py --check-ceiling inference-lab/experiments.jsonl
```
