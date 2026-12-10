#!/usr/bin/env python3
"""Append validated experiment/audit records to experiments.jsonl, summarize ledgers, or enforce ceiling audit gates.

Key safeguards:
- Budgets live in contract.json (immutable per-run caps `*_max` and floors `*_min`), preventing per-record cap raising.
- `accepted` requires `oracle_status == "passed"`, existing `raw_results` files (if listed), and zero budget violations.
- `--ingest-audit` parses the verbatim `AUDIT_JSON` block from an Auditor report and verifies `ledger_sha256` & `git_head`.
- `--check-ceiling` verifies that the latest audit is `HIT_CEILING` or `BLOCKED_EXTERNAL`, no accepted/pareto runs came
  after it, every prior `CONTINUE_LOOP` finding ID was addressed, and `auditor != "self"` unless allowed by contract.json.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

VALID_DECISIONS = ("pending", "accepted", "rejected", "pareto", "blocked")
VALID_PHASES = ("baseline", "tune", "kernel", "custom-engine", "codesign", "verify", "audit")
VALID_ORACLE_STATUS = ("not_run", "passed", "failed")
VALID_AUDIT_VERDICTS = ("CONTINUE_LOOP", "HIT_CEILING", "BLOCKED_EXTERNAL")
VALID_AUDITORS = ("subagent", "cli", "self")

METRIC_ALIASES = {
    "vram_mb_max": ("vram_mb", ("vram_used_mib",)),
    "peak_rss_mb_max": ("peak_rss_mb", ()),
    "peak_pss_mb_max": ("peak_pss_mb", ()),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    if path.exists():
        h.update(path.read_bytes())
    return h.hexdigest()


def current_git_head(cwd: Path):
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(cwd), text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        return out or None
    except Exception:
        return None


def load_ledger(ledger: Path) -> list[dict]:
    rows = []
    for lineno, raw in enumerate(ledger.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise ValueError(f"{ledger}:{lineno}: malformed JSON ({e})") from e
        if not isinstance(obj, dict):
            raise ValueError(f"{ledger}:{lineno}: expected JSON object")
        rows.append(obj)
    return rows


def load_contract(ledger: Path, explicit: Path | None = None) -> dict:
    path = explicit or (ledger.parent / "contract.json")
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError) as e:
        raise ValueError(f"Failed to parse contract {path}: {e}") from e


def effective_budget(record: dict, contract: dict) -> dict:
    """Contract budgets are authoritative and cannot be relaxed by per-record overrides."""
    merged = {}
    rec_b = record.get("budget")
    if isinstance(rec_b, dict):
        for k, v in rec_b.items():
            if v is not None:
                merged[k] = v
    con_b = contract.get("budget") or contract.get("budgets")
    if isinstance(con_b, dict):
        for k, v in con_b.items():
            if v is not None:
                merged[k] = v  # contract always wins
    return merged


def lookup_metric(metrics: dict, bkey: str):
    if bkey in METRIC_ALIASES:
        primary, fallbacks = METRIC_ALIASES[bkey]
        for k in (primary, *fallbacks):
            if metrics.get(k) is not None:
                return k, metrics[k]
        return primary, None
    if bkey.endswith("_max") or bkey.endswith("_min"):
        base = bkey[:-4]
        return base, metrics.get(base)
    return None, None


def check_budget_violations(record: dict, contract: dict | None = None) -> list[str]:
    budget = effective_budget(record, contract or {})
    metrics = record.get("metrics") or {}
    violations = []
    if not isinstance(metrics, dict):
        return ["metrics must be a JSON object"]

    for bkey, limit in budget.items():
        if not isinstance(limit, (int, float)):
            continue
        if not (bkey.endswith("_max") or bkey.endswith("_min")):
            continue
        mkey, val = lookup_metric(metrics, bkey)
        if not mkey:
            continue
        if val is None:
            if record.get("decision") == "accepted":
                violations.append(f"missing required telemetry metrics.{mkey} for budget.{bkey}={limit}")
            continue
        if isinstance(val, (int, float)):
            if bkey.endswith("_max") and float(val) > float(limit):
                violations.append(f"metrics.{mkey}={val} exceeds budget.{bkey}={limit}")
            elif bkey.endswith("_min") and float(val) < float(limit):
                violations.append(f"metrics.{mkey}={val} below budget.{bkey}={limit}")
    return violations


def merge_from_bench(record: dict, bench_path: Path):
    """Populate metrics directly from scripts/benchmark.py JSON output to prevent manual transcription typos."""
    b = json.loads(bench_path.read_text(encoding="utf-8"))
    metrics = record.setdefault("metrics", {})
    if isinstance(b.get("peak_rss_mb"), dict) and b["peak_rss_mb"].get("median") is not None:
        metrics["peak_rss_mb"] = b["peak_rss_mb"]["median"]
    if isinstance(b.get("sys_avail_mb"), dict) and b["sys_avail_mb"].get("min") is not None:
        metrics["sys_avail_mb"] = b["sys_avail_mb"]["min"]
    if isinstance(b.get("vram_used_mib"), dict) and b["vram_used_mib"].get("max") is not None:
        metrics["vram_mb"] = b["vram_used_mib"]["max"]
    if isinstance(b.get("wall_seconds"), dict) and b["wall_seconds"].get("median") is not None:
        metrics.setdefault("wall_seconds", b["wall_seconds"]["median"])
    for k, summary in (b.get("parsed_metrics_summary") or {}).items():
        if isinstance(summary, dict) and summary.get("median") is not None:
            metrics[k] = summary["median"]
    raw_list = record.setdefault("raw_results", [])
    if str(bench_path) not in raw_list:
        raw_list.append(str(bench_path))


def ingest_audit(audit_md: Path, ledger: Path, contract_path: Path | None = None, verify_git: bool = True) -> int:
    """Parse ```json AUDIT_JSON ... ``` from an Auditor output file, verify hashes, and append an audit record."""
    text = audit_md.read_text(encoding="utf-8")
    m = re.search(r"```(?:json\s+)?AUDIT_JSON\s*\n(.*?)\n```", text, flags=re.DOTALL)
    if not m:
        print(f"ERROR: No ```json AUDIT_JSON ... ``` block found in {audit_md}", file=sys.stderr)
        return 1
    try:
        rec = json.loads(m.group(1))
    except ValueError as e:
        print(f"ERROR: Malformed AUDIT_JSON block in {audit_md}: {e}", file=sys.stderr)
        return 1

    rec["type"] = "audit"
    verdict = rec.get("verdict")
    if verdict not in VALID_AUDIT_VERDICTS:
        print(f"ERROR: invalid audit verdict {verdict!r}; expected one of {VALID_AUDIT_VERDICTS}", file=sys.stderr)
        return 1
    auditor = rec.get("auditor")
    if auditor not in VALID_AUDITORS:
        print(f"ERROR: invalid auditor {auditor!r}; expected one of {VALID_AUDITORS}", file=sys.stderr)
        return 1
    if verdict == "BLOCKED_EXTERNAL" and not rec.get("blocker"):
        print("ERROR: BLOCKED_EXTERNAL audit requires non-empty 'blocker'", file=sys.stderr)
        return 1

    actual_sha = sha256_file(ledger)
    if rec.get("ledger_sha256") != actual_sha:
        print(
            f"ERROR: audit ledger_sha256 mismatch (audit={rec.get('ledger_sha256')}, actual={actual_sha}). "
            "Ledger changed since audit started — re-run Auditor.",
            file=sys.stderr,
        )
        return 1

    if verify_git and rec.get("git_head"):
        head = current_git_head(ledger.parent)
        if head and rec["git_head"] != head:
            print(
                f"ERROR: audit git_head mismatch (audit={rec['git_head']}, actual={head}). Re-run Auditor.",
                file=sys.stderr,
            )
            return 1

    contract = load_contract(ledger, contract_path)
    if auditor == "self" and not contract.get("allow_self_audit"):
        print("ERROR: auditor='self' is disallowed unless contract.json sets allow_self_audit=true", file=sys.stderr)
        return 1

    rec.setdefault("id", f"AUDIT-R{rec.get('round', '?')}")
    rec["audit_file"] = str(audit_md)
    rec["recorded_at"] = datetime.now(timezone.utc).isoformat()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")
    print(f"INGESTED {rec['id']} verdict={verdict} auditor={auditor}")
    return 0


def print_summary(ledger: Path) -> int:
    if not ledger.exists():
        print(f"Ledger not found: {ledger}", file=sys.stderr)
        return 1
    try:
        rows = load_ledger(ledger)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if not rows:
        print("Ledger is empty.")
        return 0
    print("| ID | Type/Phase | Layer | Decision/Verdict | Oracle | Metrics | Hypothesis/Notes |")
    print("|---|---|---|---|---|---|---|")
    exp_counts = {d: 0 for d in VALID_DECISIONS}
    audit_count = 0
    for r in rows:
        if r.get("type") == "audit":
            audit_count += 1
            n_f = len(r.get("findings") or [])
            note = f"auditor={r.get('auditor','-')} ({r.get('auditor_model','-')}), findings={n_f}"
            print(
                f"| {r.get('id','-')} | audit R{r.get('round','?')} | - | "
                f"**{r.get('verdict','-')}** | - | roofline={r.get('achieved_roofline_pct','-')}% | {note} |"
            )
            continue
        dec = r.get("decision", "-")
        if dec in exp_counts:
            exp_counts[dec] += 1
        m = r.get("metrics") or {}
        m_str = ", ".join(f"{k}={v}" for k, v in m.items() if v is not None) or "-"
        hyp = (r.get("hypothesis") or "").replace("|", "/")[:72]
        print(
            f"| {r.get('id','-')} | {r.get('phase','-')} | {r.get('layer_level','-')} | "
            f"{dec} | {r.get('oracle_status','-')} | {m_str} | {hyp} |"
        )
    parts = [f"{k}: {v}" for k, v in exp_counts.items() if v]
    if audit_count:
        parts.append(f"audits: {audit_count}")
    print(f"\nTotal: {len(rows)} — " + ", ".join(parts))
    return 0


def check_ceiling(ledger: Path, contract_path: Path | None = None) -> int:
    """Verify contract budgets, audit integrity, addressed findings, and terminal HIT_CEILING/BLOCKED_EXTERNAL verdict."""
    if not ledger.exists():
        print(f"Ledger not found: {ledger}", file=sys.stderr)
        return 1
    try:
        rows = load_ledger(ledger)
        contract = load_contract(ledger, contract_path)
    except ValueError as e:
        print(f"CEILING CHECK FAILED: {e}", file=sys.stderr)
        return 2

    if not rows:
        print("CEILING CHECK FAILED: ledger is empty.", file=sys.stderr)
        return 2

    errors = []
    seen_ids = set()
    open_findings: dict[str, str] = {}
    last_ship_idx = -1
    last_audit_idx = -1
    last_audit = None

    for i, r in enumerate(rows):
        rid = r.get("id")
        if rid in seen_ids:
            errors.append(f"duplicate id '{rid}'")
        elif rid:
            seen_ids.add(rid)

        if r.get("type") == "audit":
            last_audit_idx = i
            last_audit = r
            if r.get("verdict") == "CONTINUE_LOOP":
                for f in r.get("findings") or []:
                    fid = f.get("id") if isinstance(f, dict) else None
                    if fid:
                        open_findings[fid] = f.get("summary", "")
            continue

        # Legacy inline audit_verdict compatibility (only accepted if no formal audit records exist AND explicitly non-self)
        for fid in r.get("addresses") or []:
            open_findings.pop(fid, None)

        dec = r.get("decision")
        if dec in ("accepted", "pareto"):
            last_ship_idx = i
        if dec == "accepted":
            if r.get("oracle_status") != "passed":
                errors.append(f"{rid}: accepted record must have oracle_status='passed' (got {r.get('oracle_status')!r})")
            for v in check_budget_violations(r, contract):
                errors.append(f"{rid}: {v}")
        elif r.get("resource_limits_met") is True:
            for v in check_budget_violations(r, contract):
                if not v.startswith("missing required"):
                    errors.append(f"{rid} (resource_limits_met=true): {v}")

    if last_audit is None:
        errors.append("no formal audit record found — run independent Auditor and ingest via --ingest-audit")
    else:
        verdict = last_audit.get("verdict")
        if verdict not in ("HIT_CEILING", "BLOCKED_EXTERNAL"):
            errors.append(f"latest audit ({last_audit.get('id')}) has verdict={verdict!r}, not HIT_CEILING or BLOCKED_EXTERNAL")
        if last_audit_idx < last_ship_idx:
            errors.append(
                f"shipped experiment ({rows[last_ship_idx].get('id')}) recorded AFTER latest audit "
                f"({last_audit.get('id')}) — re-run independent Auditor"
            )
        if last_audit.get("auditor") == "self" and not contract.get("allow_self_audit"):
            errors.append(f"latest audit ({last_audit.get('id')}) used auditor='self' without contract allow_self_audit=true")
        if last_audit.get("verdict") == "BLOCKED_EXTERNAL" and not last_audit.get("blocker"):
            errors.append(f"{last_audit.get('id')}: BLOCKED_EXTERNAL missing 'blocker' explanation")
        if open_findings:
            errors.append("unaddressed CONTINUE_LOOP finding IDs: " + ", ".join(sorted(open_findings)))

    if errors:
        print("CEILING CHECK FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 2

    print(
        f"CEILING CHECK PASSED: {last_audit.get('id')} verdict={last_audit.get('verdict')} "
        f"(auditor={last_audit.get('auditor')}) with zero budget or open-finding violations."
    )
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, help="Print a Markdown summary table of an existing ledger")
    p.add_argument("--check-ceiling", type=Path, help="Verify contract budgets, addressed findings, and final audit verdict")
    p.add_argument("--ingest-audit", nargs=2, metavar=("AUDIT_MD", "LEDGER"), type=Path,
                   help="Ingest ```json AUDIT_JSON``` block from an Auditor markdown output into ledger")
    p.add_argument("--contract", type=Path, default=None, help="Optional explicit contract.json path (defaults to <ledger_dir>/contract.json)")
    p.add_argument("--from-bench", type=Path, default=None, help="Import median metrics directly from scripts/benchmark.py JSON output")
    p.add_argument("--no-git-check", action="store_true", help="Skip git HEAD verification during --ingest-audit")
    p.add_argument("record", nargs="?", type=Path, help="JSON experiment record file to append")
    p.add_argument("ledger", nargs="?", type=Path, help="Target experiments.jsonl path")
    a = p.parse_args()

    if a.summary:
        return print_summary(a.summary)
    if a.check_ceiling:
        return check_ceiling(a.check_ceiling, a.contract)
    if a.ingest_audit:
        return ingest_audit(a.ingest_audit[0], a.ingest_audit[1], a.contract, verify_git=not a.no_git_check)

    if not a.record or not a.ledger:
        p.error("provide <record.json> <experiments.jsonl>, or use --summary / --ingest-audit / --check-ceiling")

    try:
        record = json.loads(a.record.read_text(encoding="utf-8"))
        contract = load_contract(a.ledger, a.contract)
        existing = load_ledger(a.ledger) if a.ledger.exists() else []
    except (OSError, ValueError) as e:
        p.error(str(e))

    if not isinstance(record, dict):
        p.error("record must be a JSON object")
    if record.get("type") == "audit":
        p.error("use --ingest-audit <audit.md> <experiments.jsonl> to append audit records")

    if a.from_bench:
        try:
            merge_from_bench(record, a.from_bench)
        except (OSError, ValueError) as e:
            p.error(f"failed to read --from-bench {a.from_bench}: {e}")

    rid = record.get("id")
    if not isinstance(rid, str) or not rid.strip():
        p.error("record requires nonempty string 'id'")
    if any(r.get("id") == rid for r in existing):
        p.error(f"duplicate experiment id '{rid}'")
    if not isinstance(record.get("hypothesis"), str) or not record["hypothesis"].strip():
        p.error("record requires nonempty string 'hypothesis'")
    if record.get("phase") and record["phase"] not in VALID_PHASES:
        p.error(f"invalid phase {record['phase']!r}; expected one of {VALID_PHASES}")
    if record.get("decision") not in VALID_DECISIONS:
        p.error(f"invalid decision; expected one of {VALID_DECISIONS}")
    if record.get("oracle_status") not in VALID_ORACLE_STATUS:
        p.error(f"invalid oracle_status {record.get('oracle_status')!r}; expected one of {VALID_ORACLE_STATUS}")

    # Validate raw_results paths exist on disk and hash them for tamper-evidence
    raw_hashes = {}
    for rp in record.get("raw_results") or []:
        rpath = Path(rp)
        if not rpath.exists():
            # Also try relative to ledger parent
            alt = a.ledger.parent / rp
            rpath = alt if alt.exists() else rpath
        if not rpath.exists():
            p.error(f"raw_results path does not exist: {rp}")
        raw_hashes[str(rp)] = sha256_file(rpath)
    if raw_hashes:
        record["raw_result_sha256"] = raw_hashes

    violations = check_budget_violations(record, contract)
    hard_violations = [v for v in violations if not v.startswith("missing required")]

    if record["decision"] == "accepted":
        errs = []
        if not record.get("metrics") or not record.get("quality") or record.get("resource_limits_met") is not True:
            errs.append("accepted record requires nonempty metrics, quality evidence, and resource_limits_met=true")
        if record.get("oracle_status") != "passed":
            errs.append(f"accepted record requires oracle_status='passed' (got {record.get('oracle_status')!r})")
        errs.extend(violations)
        if errs:
            p.error("cannot accept record: " + "; ".join(errs))
    elif hard_violations and record.get("resource_limits_met") is True:
        p.error("budget violation incompatible with resource_limits_met=true: " + "; ".join(hard_violations))

    record["recorded_at"] = datetime.now(timezone.utc).isoformat()
    try:
        serialized = json.dumps(record, allow_nan=False)
    except ValueError as e:
        p.error(f"record contains non-JSON-safe value (NaN/Inf): {e}")

    a.ledger.parent.mkdir(parents=True, exist_ok=True)
    with a.ledger.open("a", encoding="utf-8") as f:
        f.write(serialized + "\n")
    print(rid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
