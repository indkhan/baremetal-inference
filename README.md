# Baremetal Inference — Agent Skill v0.2.0

A portable Agent Skills package for deep, hardware-specific AI inference engineering — from tuning existing runtimes all the way to building **single-model, single-target custom bare-metal engines** (C/C++/Rust, target-native weight packers, on-chip SRAM/VTCM fusion, storage-backed MoE/table streaming, and NPU/GPU/SIMD kernels).

## Installation

Clone this repository directly into your agent's project skills folder:

```bash
# Codex / Google Antigravity
git clone https://github.com/indkhan/baremetal-inference.git .agents/skills/baremetal-inference

# Claude Code
git clone https://github.com/indkhan/baremetal-inference.git .claude/skills/baremetal-inference
```

| Agent | Project location |
|---|---|
| Claude Code | `.claude/skills/baremetal-inference/` |
| Codex | `.agents/skills/baremetal-inference/` |
| Google Antigravity | `.agents/skills/baremetal-inference/` |

## Example Prompts

- **Extreme memory-constrained mobile deployment:**
  > `Use baremetal-inference to run Qwen4-35B-A3B on my connected Galaxy Z Fold (adb) using at most 6 GB RAM. Measure the real device, inspect the model tensors, and if existing engines can't fit or exploit the hardware, build a custom native runtime + weight packer + streaming/accelerator kernels. Verify layer-by-layer against reference outputs and iterate until near hardware ceilings.`
- **Desktop/GPU/Edge bare-metal optimization:**
  > `Use baremetal-inference to maximize decode tok/s for MODEL on this physical machine while keeping reference quality. Probe hardware & toolchains, inspect the weights, build a baseline, and iterate down through quantization, layout, memory schedule, and custom kernels.`

## Package Structure

- `SKILL.md` — Core engineering laws, 6-phase deep workflow, and tier escalation rules (Tune → Kernel Surgery → Custom Bare-Metal Engine).
- `references/custom-engine-playbook.md` — Step-by-step blueprint for building a single-model bare-metal engine from scratch (byte partitioning, golden tensor oracle, scalar vertical slice, weight packer, SRAM/VTCM fusion, `O_DIRECT` flash streaming).
- `references/hardware-targets.md` — Concrete bare-metal tactics and cross-compilation workflows for Android/Hexagon/Adreno/ARMv9, Apple Silicon/Metal, NVIDIA/AMD/Intel GPUs, and x86/ARM/RISC-V CPUs.
- `references/optimization-atlas.md` — Bottleneck-to-optimization map covering modern LLMs (MoE, Engram/tables, hybrid Gated DeltaNet/SSM+Attention, MTP), ASR, TTS, Vision, Diffusion, and Embeddings.
- `references/workbench.md` — Target profiling, cross-compile/push/run protocol, memory accounting, and roofline math.
- `references/validation.md` — Layer-by-layer golden tensor oracle verification, task quality checks, and measurement discipline.
- `references/case-studies.md` — Architectural teardowns of real extreme deployments (e.g., Galaxy Z Fold 8 Hexagon v81 Qwen4-35B-A3B + Engram, Geode, Swiftlet, SSDMoE, llama2.c).
- `scripts/` (Python 3.9+, zero third-party dependencies):
  - `probe.py` — Local + `--adb` Android target hardware, ISA, NPU node, storage, and build toolchain probe.
  - `inspect_model.py` — Zero-RAM-overhead `.safetensors` / `.gguf` / `config.json` tensor auditor and hot-vs-cold memory budget calculator.
  - `compare_tensors.py` — Binary tensor oracle verifier (`f32`/`f16`, max/mean abs diff, RMSE, cosine similarity, top-k logit match).
  - `benchmark.py` — Wall-time + peak RSS + structured `METRIC:` harness runner with warmup, stats, and failure log capture.
  - `record_experiment.py` — Append-only `experiments.jsonl` ledger recorder and `--summary` Pareto table generator.
- `assets/experiment-template.json` & `assets/eval-cases.md` — Experiment schema and behavioral evaluation suite.

## Notes

- Run in a local session with access to the real target (directly or via authorized `adb`/`ssh`). Without target access, the skill produces cross-compiled target binaries, host-verified math, and target-side harnesses clearly labeled as unmeasured on target.
- All bundled Python scripts require only the Python 3.9+ standard library.
