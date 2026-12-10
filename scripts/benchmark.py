#!/usr/bin/env python3
"""Cross-platform foreground/server benchmark runner with live peak RSS, VRAM, available RAM, energy & METRIC: JSON capture.

Features:
- Peak RSS on Windows (GetProcessMemoryInfo), Linux (os.wait4 ru_maxrss / VmHWM), and macOS (os.wait4 ru_maxrss bytes).
- Background telemetry sampler (~100 ms) during each run capturing true PEAK VRAM (NVIDIA multi-GPU or AMD rocm-smi),
  MINIMUM sys_avail_mb, PEAK gpu_temp_c, active P-state, and power/energy (NVIDIA power.draw / Linux RAPL).
- Optional `--pid <server_pid>` for persistent local servers, `--cooldown <sec>`, and Windows process-tree kill on timeout.
"""
import argparse
import ctypes
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path


def _win_mem_info_from_handle(proc_handle):
    if platform.system() != "Windows":
        return None, None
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
            return (
                round(pmc.PeakWorkingSetSize / (1024 * 1024), 3),
                round(pmc.WorkingSetSize / (1024 * 1024), 3),
            )
    except Exception:
        return None, None
    return None, None


def sample_pid_memory_mb(pid: int | None):
    if pid is None:
        return None, None
    if platform.system() == "Windows":
        try:
            k32 = ctypes.WinDLL("kernel32.dll")
            h = k32.OpenProcess(0x1010, False, int(pid)) or k32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return None, None
            try:
                return _win_mem_info_from_handle(h)
            finally:
                k32.CloseHandle(h)
        except Exception:
            return None, None
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        peak, cur = None, None
        for line in status.read_text(errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                peak = round(int(line.split()[1]) / 1024.0, 3)
            elif line.startswith("VmRSS:"):
                cur = round(int(line.split()[1]) / 1024.0, 3)
        return peak, cur
    return None, None


def sample_sys_avail_mb():
    sysname = platform.system()
    if sysname == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.WinDLL("kernel32.dll").GlobalMemoryStatusEx(ctypes.byref(ms)):
                return round(ms.ullAvailPhys / (1024 * 1024), 1)
        except Exception:
            return None
    elif sysname == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    return None


def sample_gpu():
    """Poll NVIDIA (all visible GPUs) or AMD ROCm VRAM/temp/power/P-state."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free,temperature.gpu,pstate,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                used_sum = free_sum = power_sum = 0.0
                max_temp = 0.0
                pstates = []
                for line in out.splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) < 4:
                        continue
                    used_sum += float(parts[0])
                    free_sum += float(parts[1])
                    max_temp = max(max_temp, float(parts[2]))
                    pstates.append(parts[3])
                    if len(parts) >= 5 and parts[4] not in ("", "[N/A]", "N/A"):
                        power_sum += float(parts[4])
                return {
                    "vendor": "nvidia",
                    "vram_used_mib": round(used_sum, 1),
                    "vram_free_mib": round(free_sum, 1),
                    "gpu_temp_c": round(max_temp, 1),
                    "pstate": ",".join(pstates),
                    "power_w": round(power_sum, 2) if power_sum > 0 else None,
                }
        except Exception:
            pass
    if shutil.which("rocm-smi"):
        try:
            out = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram", "--json"], text=True, timeout=4, stderr=subprocess.DEVNULL)
            data = json.loads(out)
            used_b = sum(float(v.get("VRAM Total Used Memory (B)", 0)) for v in data.values() if isinstance(v, dict))
            tot_b = sum(float(v.get("VRAM Total Memory (B)", 0)) for v in data.values() if isinstance(v, dict))
            return {
                "vendor": "amd",
                "vram_used_mib": round(used_b / (1024 ** 2), 1),
                "vram_free_mib": round(max(0.0, tot_b - used_b) / (1024 ** 2), 1),
                "gpu_temp_c": None,
                "pstate": None,
                "power_w": None,
            }
        except Exception:
            pass
    return None


def sample_rapl_uj():
    """Read Linux Intel/AMD RAPL package energy in microjoules if accessible."""
    if platform.system() != "Linux":
        return None
    total = 0
    found = False
    for p in Path("/sys/class/powercap").glob("intel-rapl:*/energy_uj"):
        try:
            total += int(p.read_text().strip())
            found = True
        except OSError:
            pass
    return total if found else None


def kill_proc_tree(proc):
    if platform.system() == "Windows":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.kill()


def wait_child_with_peak_rss(proc, timeout):
    """Wait for process, returning (stdout, stderr, returncode, child_peak_rss_mb, status)."""
    if platform.system() == "Windows":
        try:
            out, err = proc.communicate(timeout=timeout)
            peak, _ = _win_mem_info_from_handle(proc._handle) if hasattr(proc, "_handle") and proc._handle else (None, None)
            return out, err, proc.returncode, peak, ("ok" if proc.returncode == 0 else "failed")
        except subprocess.TimeoutExpired:
            kill_proc_tree(proc)
            out, err = proc.communicate()
            return out, err, None, None, "timeout"

    # POSIX: read pipes in threads and reap with os.wait4 to capture exact ru_maxrss!
    out_chunks, err_chunks = [], []
    t_out = threading.Thread(target=lambda: out_chunks.append(proc.stdout.read()), daemon=True)
    t_err = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True)
    t_out.start()
    t_err.start()
    deadline = time.perf_counter() + timeout
    peak_rss_mb = None
    timed_out = False
    while True:
        try:
            pid, wait_status, rusage = os.wait4(proc.pid, os.WNOHANG)
        except ChildProcessError:
            pid = proc.pid
            wait_status = 0
            rusage = None
        if pid != 0:
            if rusage is not None and rusage.ru_maxrss > 0:
                # macOS reports ru_maxrss in bytes; Linux reports KiB
                div = (1024 * 1024) if platform.system() == "Darwin" else 1024.0
                peak_rss_mb = round(rusage.ru_maxrss / div, 3)
            code = os.waitstatus_to_exitcode(wait_status) if hasattr(os, "waitstatus_to_exitcode") else (wait_status >> 8)
            proc.returncode = code
            break
        if time.perf_counter() >= deadline:
            timed_out = True
            kill_proc_tree(proc)
            try:
                os.wait4(proc.pid, 0)
            except ChildProcessError:
                pass
            code = None
            break
        time.sleep(0.02)
    t_out.join(timeout=2)
    t_err.join(timeout=2)
    out = "".join(out_chunks)
    err = "".join(err_chunks)
    status = "timeout" if timed_out else ("ok" if code == 0 else "failed")
    return out, err, code, peak_rss_mb, status


def run_once(cmd, timeout, server_pid=None, poll_gpu=False, sample_ms=100):
    rapl0 = sample_rapl_uj()
    t0 = time.perf_counter()

    # Live background sampler captures true peaks/mins DURING execution (not post-exit idle!)
    stop_ev = threading.Event()
    peaks = {
        "max_vram_used_mib": None,
        "min_vram_free_mib": None,
        "max_gpu_temp_c": None,
        "pstates": set(),
        "power_samples": [],
        "min_sys_avail_mb": None,
        "max_server_peak_rss_mb": None,
        "last_server_rss_mb": None,
    }

    def sampler():
        while not stop_ev.is_set():
            av = sample_sys_avail_mb()
            if av is not None:
                peaks["min_sys_avail_mb"] = av if peaks["min_sys_avail_mb"] is None else min(peaks["min_sys_avail_mb"], av)
            if server_pid is not None:
                sp, sc = sample_pid_memory_mb(server_pid)
                if sp is not None:
                    peaks["max_server_peak_rss_mb"] = max(sp, peaks["max_server_peak_rss_mb"] or 0.0)
                if sc is not None:
                    peaks["last_server_rss_mb"] = sc
            if poll_gpu:
                g = sample_gpu()
                if g:
                    vu = g["vram_used_mib"]
                    vf = g["vram_free_mib"]
                    peaks["max_vram_used_mib"] = vu if peaks["max_vram_used_mib"] is None else max(peaks["max_vram_used_mib"], vu)
                    peaks["min_vram_free_mib"] = vf if peaks["min_vram_free_mib"] is None else min(peaks["min_vram_free_mib"], vf)
                    if g.get("gpu_temp_c") is not None:
                        peaks["max_gpu_temp_c"] = g["gpu_temp_c"] if peaks["max_gpu_temp_c"] is None else max(peaks["max_gpu_temp_c"], g["gpu_temp_c"])
                    if g.get("pstate"):
                        peaks["pstates"].add(g["pstate"])
                    if g.get("power_w") is not None:
                        peaks["power_samples"].append(g["power_w"])
            stop_ev.wait(sample_ms / 1000.0)

    sampler_thread = threading.Thread(target=sampler, daemon=True)
    sampler_thread.start()

    stdout_text = stderr_text = ""
    code = 0
    child_peak_rss = None
    status = "ok"
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        stdout_text, stderr_text, code, child_peak_rss, status = wait_child_with_peak_rss(proc, timeout)
    except OSError as e:
        stderr_text = str(e)
        status, code = "launch_error", None
    finally:
        stop_ev.set()
        sampler_thread.join(timeout=1.0)

    wall = time.perf_counter() - t0
    rapl1 = sample_rapl_uj()
    cpu_energy_j = round((rapl1 - rapl0) / 1e6, 3) if (rapl0 is not None and rapl1 is not None and rapl1 >= rapl0) else None
    gpu_avg_w = round(statistics.mean(peaks["power_samples"]), 2) if peaks["power_samples"] else None
    gpu_energy_j = round(gpu_avg_w * wall, 3) if gpu_avg_w is not None else None

    metrics = {}
    for line in stdout_text.splitlines():
        if line.startswith("METRIC:"):
            try:
                parsed = json.loads(line[len("METRIC:"):].strip())
                if isinstance(parsed, dict):
                    metrics.update(parsed)
            except ValueError:
                pass

    gpu_out = None
    if poll_gpu and peaks["max_vram_used_mib"] is not None:
        gpu_out = {
            "max_vram_used_mib": peaks["max_vram_used_mib"],
            "min_vram_free_mib": peaks["min_vram_free_mib"],
            "max_gpu_temp_c": peaks["max_gpu_temp_c"],
            "pstates_seen": sorted(peaks["pstates"]),
            "avg_power_w": gpu_avg_w,
            "est_energy_j": gpu_energy_j,
        }

    row = {
        "wall_seconds": round(wall, 6),
        "status": status,
        "exit_code": code,
        "peak_rss_mb": peaks["max_server_peak_rss_mb"] if peaks["max_server_peak_rss_mb"] is not None else child_peak_rss,
        "server_rss_mb": peaks["last_server_rss_mb"],
        "sys_avail_mb": peaks["min_sys_avail_mb"],
        "cpu_energy_j": cpu_energy_j,
        "gpu": gpu_out,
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
    p.add_argument("--cooldown", type=float, default=0.0, help="Seconds to pause between runs (thermal stability)")
    p.add_argument("--pid", type=int, default=None, help="Optional persistent local server PID to sample peak RSS")
    p.add_argument("--gpu", action="store_true", help="Sample NVIDIA/AMD GPU VRAM, temp, P-state & power during runs")
    p.add_argument("--sample-ms", type=int, default=100, help="Background telemetry polling interval in ms (default 100)")
    p.add_argument("--out", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()

    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or a.runs < 1 or a.warmup < 0 or a.timeout <= 0:
        p.error("supply command after --, positive --runs/--timeout and nonnegative --warmup")

    warnings = []
    if Path(cmd[0]).name.lower() in ("adb", "adb.exe", "ssh", "ssh.exe"):
        warnings.append(
            "Command invokes adb/ssh: host peak_rss_mb measures the local client, NOT the remote target! "
            "Emit target-side RSS/PSS/VRAM inside METRIC: JSON from the remote harness."
        )

    rows = []
    for i in range(a.warmup + a.runs):
        if i > 0 and a.cooldown > 0:
            time.sleep(a.cooldown)
        row = run_once(cmd, a.timeout, server_pid=a.pid, poll_gpu=a.gpu, sample_ms=a.sample_ms)
        row["warmup"] = i < a.warmup
        rows.append(row)
        if row["status"] != "ok":
            break

    measured = [r for r in rows if not r["warmup"] and r["status"] == "ok"]
    complete = len(measured) == a.runs and all(r["status"] == "ok" for r in rows)

    wall_samples = [r["wall_seconds"] for r in measured]
    rss_samples = [r["peak_rss_mb"] for r in measured if r["peak_rss_mb"] is not None]
    avail_samples = [r["sys_avail_mb"] for r in measured if r["sys_avail_mb"] is not None]
    vram_samples = [r["gpu"]["max_vram_used_mib"] for r in measured if r.get("gpu") and r["gpu"].get("max_vram_used_mib") is not None]
    power_samples = [r["gpu"]["avg_power_w"] for r in measured if r.get("gpu") and r["gpu"].get("avg_power_w") is not None]

    metric_buckets = defaultdict(list)
    for r in measured:
        if r.get("parsed_metrics"):
            for k, v in r["parsed_metrics"].items():
                if isinstance(v, (int, float)):
                    metric_buckets[k].append(float(v))

    data = {
        "schema": 4,
        "command": cmd,
        "server_pid": a.pid,
        "complete": complete,
        "warnings": warnings,
        "wall_seconds": summarize(wall_samples),
        "peak_rss_mb": summarize(rss_samples),
        "sys_avail_mb": summarize(avail_samples),
        "vram_used_mib": summarize(vram_samples),
        "gpu_power_w": summarize(power_samples),
        "parsed_metrics_summary": {k: summarize(v) for k, v in sorted(metric_buckets.items())},
        "runs": rows,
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
