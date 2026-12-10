# Autonomous Audit-Until-Ceiling Loop

This protocol prevents premature stopping and self-certification while avoiding infinite loops. It is the single source of truth referenced by `SKILL.md`, `references/validation.md`, and `assets/eval-cases.md`.

## 1. Closed-Loop Flow

```
[Optimization Round N]
  -> verify oracle + task gates + contract budgets -> commit in workspace
  -> update inference-lab/STATE.md
  -> compute ledger SHA-256 and git HEAD
         |
         v
[Spawn Fresh Independent Auditor]
  -> pass assets/auditor-prompt.md VERBATIM + file paths (do NOT edit or bias the brief)
  -> save Auditor reply to inference-lab/audits/audit_RN.md
  -> ingest via: python3 <SKILL_DIR>/scripts/record_experiment.py --ingest-audit inference-lab/audits/audit_RN.md inference-lab/experiments.jsonl
         |
         +--> VERDICT: CONTINUE_LOOP
         |      Do NOT stop or ask the user. Record open finding IDs in STATE.md.
         |      Run Round N+1 addressing every finding ID (`"addresses": ["RN-F1", ...]`),
         |      verify gates, commit, and spawn a fresh Round N+1 Auditor.
         |
         +--> VERDICT: HIT_CEILING
         |      Run `record_experiment.py --check-ceiling` -> proceed to Phase 6 delivery.
         |
         +--> VERDICT: BLOCKED_EXTERNAL
                Run `record_experiment.py --check-ceiling` -> report the exact blocker
                and user gate clearly, delivering the best verified artifact so far.
```

## 2. Harness-Agnostic Auditor Spawning (Fallback Order)

Spawn a **fresh agent with no shared conversation context**, read-only if possible, **preferring a different model or provider** when available (to eliminate shared blind spots):

1. **Harness-native subagent / delegate tool** (e.g., Antigravity `invoke_subagent`/`delegate_task`, Claude Code `Agent`/`Task`, Codex `spawn_agent`, or equivalent read-only reviewer).
2. **Fresh headless CLI process** if no subagent tool exists: pipe `assets/auditor-prompt.md` + paths into an available CLI (`claude -p`, `codex exec`, `gemini -p`, `opencode run`) and capture stdout to `audits/audit_RN.md`. Record `"auditor": "cli"`.
3. **Last-resort fresh-context self-audit** (only when no subagent or CLI exists AND `contract.json` explicitly sets `"allow_self_audit": true`): re-read only the raw files listed in `auditor-prompt.md` with no reliance on prior summaries, and record `"auditor": "self"`. `--check-ceiling` rejects `auditor: "self"` unless `allow_self_audit: true` is set in `contract.json`.

## 3. Unified Ceiling & Loop-Termination Rules

- **Minimum roofline rule:** `HIT_CEILING` is disallowed while the primary bottleneck stage is below `~60%` of its measured target roofline, unless the Auditor documents a concrete structural/algorithmic barrier (e.g., unavoidable random storage latency or non-repackable codebook entropy under a hard RAM cap).
- **Continue threshold:** `CONTINUE_LOOP` applies when any concrete, realistic, within-scope lossless optimization has a roofline-backed predicted gain `>= ~10%` on a primary objective, OR when any shipped preset has a correctness, gate, or contract-budget violation.
- **Anti-infinite-loop guard:**
  - Every `CONTINUE_LOOP` finding must cite a measured roofline gap + calculation (not speculative hand-waving) and must NOT repeat an experiment already rejected in `experiments.jsonl` without new evidence.
  - Honor `max_audit_rounds` and `time_budget_minutes` in `contract.json` (defaults if unset: `max_audit_rounds = 5`).
  - After **two consecutive rounds each yielding `< 5%` net gain** on the primary objective with no larger tier escalation left, the Auditor must issue `HIT_CEILING` or `BLOCKED_EXTERNAL`.

## 4. Session & Context-Compaction Resume (`STATE.md`)

Long bare-metal loops routinely span context compactions or restarts. At the end of every round, overwrite `inference-lab/STATE.md` with:
- Current round number and `git HEAD`
- Best verified preset(s) and key metrics
- Open Auditor finding IDs (from the latest `CONTINUE_LOOP`)
- Exact next action to execute

On startup, if `inference-lab/STATE.md` exists, read it first and resume directly from the next pending action.

## 5. Anti-Gaming Enforcement (`record_experiment.py`)

- Budgets live in **`inference-lab/contract.json`** (written in Phase 0), never silently raised per-record.
- `--ingest-audit` verifies `ledger_sha256` and `git_head` before appending the `audit` record.
- `--check-ceiling` fails (exit 2) if:
  - No `HIT_CEILING` or `BLOCKED_EXTERNAL` audit record exists, OR it is not the **last** audit record.
  - Any `accepted` or `pareto` experiment was appended *after* the final audit record.
  - Any finding ID from an earlier `CONTINUE_LOOP` audit was never addressed (`"addresses": ["R1-F1"]`) by a later experiment.
  - Any accepted/limit-met experiment violates `contract.json` caps (`*_max`) or floors (`*_min`).
  - The final audit used `"auditor": "self"` without `"allow_self_audit": true` in `contract.json`.
