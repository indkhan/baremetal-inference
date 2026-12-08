#!/usr/bin/env python3
"""Append a validated experiment record to experiments.jsonl, or summarize an existing ledger."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

VALID_DECISIONS = ("pending", "accepted", "rejected", "pareto", "blocked")


def print_summary(ledger: Path):
    if not ledger.exists():
        print(f"Ledger not found: {ledger}", file=sys.stderr)
        return 1
    rows = []
    for line in ledger.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        print("Ledger is empty.")
        return 0
    print("| ID | Phase | Layer | Decision | Oracle | Metrics | Hypothesis |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        m = r.get("metrics") or {}
        m_str = ", ".join(f"{k}={v}" for k, v in m.items() if v is not None) or "-"
        hyp = (r.get("hypothesis") or "").replace("|", "/")[:80]
        print(
            f"| {r.get('id','-')} | {r.get('phase','-')} | {r.get('layer_level','-')} | "
            f"{r.get('decision','-')} | {r.get('oracle_status','-')} | {m_str} | {hyp} |"
        )
    counts = {d: sum(1 for r in rows if r.get("decision") == d) for d in VALID_DECISIONS}
    print(f"\nTotal: {len(rows)} — " + ", ".join(f"{k}: {v}" for k, v in counts.items() if v))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, help="Print a Markdown summary table of an existing ledger")
    p.add_argument("record", nargs="?", type=Path, help="JSON experiment record file to append")
    p.add_argument("ledger", nargs="?", type=Path, help="Target experiments.jsonl path")
    a = p.parse_args()

    if a.summary:
        return print_summary(a.summary)

    if not a.record or not a.ledger:
        p.error("provide <record.json> <experiments.jsonl>, or use --summary <experiments.jsonl>")

    try:
        record = json.loads(a.record.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        p.error(str(e))

    if (
        not isinstance(record, dict)
        or not isinstance(record.get("id"), str)
        or not record["id"].strip()
        or not isinstance(record.get("hypothesis"), str)
        or not record["hypothesis"].strip()
    ):
        p.error("record requires nonempty string 'id' and 'hypothesis'")

    if record.get("decision") not in VALID_DECISIONS:
        p.error(f"invalid decision; expected one of {VALID_DECISIONS}")

    if record["decision"] == "accepted":
        if not record.get("metrics") or not record.get("quality") or record.get("resource_limits_met") is not True:
            p.error("accepted record requires nonempty metrics, quality evidence, and resource_limits_met=true")
        if record.get("oracle_status") == "failed":
            p.error("cannot accept a record whose oracle_status is 'failed'")

    record["recorded_at"] = datetime.now(timezone.utc).isoformat()
    a.ledger.parent.mkdir(parents=True, exist_ok=True)
    with a.ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    print(record["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
