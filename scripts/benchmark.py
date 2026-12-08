#!/usr/bin/env python3
"""Run a foreground benchmark command with warmup, repeats, peak RSS capture, and METRIC: JSON parsing.

Native harnesses can emit lines like:
    METRIC: {"prefill_tok_s": 512.0, "decode_tok_s": 22.1, "peak_rss_mb": 5900}
and this runner will automatically aggregate them across measured runs.
"""
import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


def _win_peak_rss_mb(proc_handle):
    if platform.system() != "Windows":
        return None
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        psapi = ctypes.WinDLL("psapi.dll")
        if psapi.GetProcessMemoryInfo(int(proc_handle), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 3)
    except Exception:
        return None
    return None


def run_once(cmd, timeout):
    t0 = time.perf_counter()
    peak_rss_mb = None
    stdout_text = ""
    stderr_text = ""
    status = "ok"
    code = 0

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        try:
            stdout_text, stderr_text = proc.communicate(timeout=timeout)
            code = proc.returncode
            status = "ok" if code == 0 else "failed"
            if platform.system() == "Windows" and hasattr(proc, "_handle") and proc._handle:
                peak_rss_mb = _win_peak_rss_mb(proc._handle)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout_text, stderr_text = proc.communicate()
            status, code = "timeout", None
    except OSError as e:
        stderr_text = str(e)
        status, code = "launch_error", None

    wall = time.perf_counter() - t0
    metrics = {}
    for line in stdout_text.splitlines():
        if line.startswith("METRIC:"):
            raw = line[len("METRIC:"):].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    metrics.update(parsed)
            except ValueError:
                pass

    row = {
        "wall_seconds": round(wall, 6),
        "status": status,
        "exit_code": code,
        "peak_rss_mb": peak_rss_mb,
        "parsed_metrics": metrics or None,
    }
    if status != "ok":
        row["stdout_tail"] = stdout_text[-1000:]
        row["stderr_tail"] = stderr_text[-1500:]
    return row


def summarize(values):
    if not values:
        return None
    med = statistics.median(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    cv_pct = (sd / mean * 100.0) if mean else 0.0
    return {
        "n": len(values),
        "median": round(med, 6),
        "mean": round(mean, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "cv_pct": round(cv_pct, 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--out", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()

    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or a.runs < 1 or a.warmup < 0 or a.timeout <= 0:
        p.error("supply command after --, positive --runs/--timeout and nonnegative --warmup")

    rows = []
    for i in range(a.warmup + a.runs):
        row = run_once(cmd, a.timeout)
        row["warmup"] = i < a.warmup
        rows.append(row)
        if row["status"] != "ok":
            break

    measured = [r for r in rows if not r["warmup"] and r["status"] == "ok"]
    complete = len(measured) == a.runs and all(r["status"] == "ok" for r in rows)

    wall_samples = [r["wall_seconds"] for r in measured]
    rss_samples = [r["peak_rss_mb"] for r in measured if r["peak_rss_mb"] is not None]

    metric_buckets = defaultdict(list)
    for r in measured:
        if r.get("parsed_metrics"):
            for k, v in r["parsed_metrics"].items():
                if isinstance(v, (int, float)):
                    metric_buckets[k].append(float(v))

    data = {
        "schema": 2,
        "command": cmd,
        "complete": complete,
        "wall_seconds": summarize(wall_samples),
        "peak_rss_mb": summarize(rss_samples),
        "parsed_metrics_summary": {k: summarize(v) for k, v in sorted(metric_buckets.items())},
        "runs": rows,
        "notes": [
            "Wall time includes process startup unless the target binary emits steady-state METRIC: JSON lines.",
            "On Linux/macOS/Android, emit native peak RSS/PSS/VRAM/page-cache inside METRIC: JSON or wrap with /usr/bin/time -v / dumpsys meminfo.",
        ],
    }

    payload = json.dumps(data, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
