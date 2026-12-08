#!/usr/bin/env python3
"""Read-only hardware, accelerator, and build-toolchain probe (local + optional --adb Android target).

No network access, no installs, no destructive benchmarks. Missing probes are unknown, not absent.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


def run(args, timeout=12):
    if not args or not shutil.which(args[0]):
        return {"status": "unavailable"}
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
        return {
            "status": "ok" if p.returncode == 0 else "failed",
            "exit_code": p.returncode,
            "output": p.stdout[:24000].strip(),
            "error": p.stderr[:2000].strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"status": "error", "error": str(e)}


def read_text(path, limit=24000):
    try:
        return Path(path).read_text(errors="replace")[:limit]
    except OSError:
        return None


def probe_toolchains():
    tools = [
        "clang", "clang++", "gcc", "g++", "cl", "cmake", "ninja", "make",
        "rustc", "cargo", "nvcc", "hipcc", "vulkaninfo", "clinfo",
        "adb", "fastboot", "xcodebuild", "xcrun", "nsys", "ncu", "perf",
        "hexagon-clang", "qnn-context-binary-generator",
    ]
    found = {}
    for t in tools:
        loc = shutil.which(t)
        if loc:
            found[t] = loc
    env_keys = [
        "ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_SDK_ROOT", "ANDROID_HOME",
        "HEXAGON_SDK_ROOT", "QNN_SDK_ROOT", "CUDA_PATH", "CUDA_HOME",
        "ROCM_PATH", "VULKAN_SDK",
    ]
    env_found = {k: os.environ[k] for k in env_keys if os.environ.get(k)}
    return {"binaries": found, "sdk_env": env_found}


def probe_adb(serial=None):
    if not shutil.which("adb"):
        return {"status": "unavailable", "error": "adb not in PATH"}
    base = ["adb"] + (["-s", serial] if serial else [])
    devices = run(["adb", "devices", "-l"], timeout=10)
    if devices.get("status") != "ok":
        return {"status": "failed", "devices": devices}

    def sh(cmd):
        return run(base + ["shell", cmd], timeout=12)

    props = sh(
        "for p in ro.product.model ro.product.device ro.board.platform ro.soc.model "
        "ro.soc.manufacturer ro.hardware ro.product.cpu.abi ro.product.cpu.abilist "
        "ro.build.version.release ro.build.version.sdk; do echo \"$p=$(getprop $p)\"; done"
    )
    cpuinfo = sh("cat /proc/cpuinfo")
    meminfo = sh("cat /proc/meminfo")
    storage = sh("df -k /data/local/tmp /data 2>/dev/null")
    accel_nodes = sh(
        "ls -la /dev/adsprpc* /dev/cdsprpc* /dev/kgsl* /dev/mali* /dev/dri* "
        "/vendor/lib64/libcdsprpc.so /vendor/lib64/libOpenCL.so /vendor/lib64/libvulkan.so "
        "2>&1"
    )
    cpu_topology = sh(
        "for c in /sys/devices/system/cpu/cpu[0-9]*; do "
        "f=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo ?); "
        "p=$(cat $c/regs/identification/midr_el1 2>/dev/null || echo ?); "
        "echo \"$(basename $c): max_khz=$f midr=$p\"; done"
    )
    thermals = sh(
        "for z in /sys/class/thermal/thermal_zone*; do "
        "t=$(cat $z/type 2>/dev/null); v=$(cat $z/temp 2>/dev/null); "
        "echo \"$t=$v\"; done | head -n 40"
    )
    return {
        "status": "ok",
        "serial": serial or "default",
        "devices": devices,
        "properties": props,
        "cpu_topology": cpu_topology,
        "cpuinfo": cpuinfo,
        "meminfo": meminfo,
        "storage": storage,
        "accelerator_nodes_and_libs": accel_nodes,
        "thermals": thermals,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Optional output JSON path")
    p.add_argument("--disk-path", default=".", help="Path on workload volume")
    p.add_argument(
        "--adb",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        help="Also probe a connected Android device via adb (optionally pass device serial)",
    )
    a = p.parse_args()

    disk = shutil.disk_usage(a.disk_path)
    osname = platform.system()
    result = {
        "schema": 2,
        "scope": "host + adb target" if a.adb else "local execution environment; confirm physical target",
        "host": {
            "os": osname,
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "volume_bytes": disk._asdict(),
        },
        "toolchains": probe_toolchains(),
        "probes": {},
    }
    probes = result["probes"]

    if osname == "Linux":
        probes["lscpu"] = run(["lscpu", "-J"])
        probes["meminfo"] = read_text("/proc/meminfo")
        probes["accelerators_pci"] = run(["lspci", "-nn"])
        probes["virtualization"] = run(["systemd-detect-virt"])
        probes["storage"] = run(["lsblk", "-J", "-o", "NAME,TYPE,SIZE,ROTA,TRAN"])
        probes["accel_devs"] = run(["sh", "-c", "ls -la /dev/dri /dev/accel /dev/kfd 2>&1"])
    elif osname == "Windows":
        shell = "powershell" if shutil.which("powershell") else "pwsh"
        ps_cmds = {
            "cpu": "Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L2CacheSize,L3CacheSize | ConvertTo-Json -Compress",
            "memory": "Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory,TotalVirtualMemorySize,FreeVirtualMemory | ConvertTo-Json -Compress",
            "gpu": "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM,Status | ConvertTo-Json -Compress",
            "storage": "Get-CimInstance Win32_DiskDrive | Select-Object Model,InterfaceType,MediaType,Size | ConvertTo-Json -Compress",
        }
        for name, cmd in ps_cmds.items():
            probes[name] = run([shell, "-NoProfile", "-NonInteractive", "-Command", cmd])
    elif osname == "Darwin":
        probes["sysctl"] = run([
            "sysctl", "hw.model", "hw.memsize", "hw.physicalcpu", "hw.logicalcpu",
            "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu",
            "hw.l1dcachesize", "hw.l2cachesize",
            "hw.optional.arm.FEAT_DotProd", "hw.optional.arm.FEAT_I8MM",
            "hw.optional.arm.FEAT_BF16", "hw.optional.arm.FEAT_SME",
        ])
        probes["gpu"] = run(["system_profiler", "SPDisplaysDataType", "-json"])
        probes["memory_pressure"] = run(["vm_stat"])

    probes["nvidia"] = run([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap,power.limit",
        "--format=csv,noheader",
    ])
    probes["rocm"] = run(["rocminfo"])
    probes["vulkan"] = run(["vulkaninfo", "--summary"])
    probes["opencl"] = run(["clinfo", "-l"])

    if a.adb is not None:
        serial = None if a.adb == "__DEFAULT__" else a.adb
        result["adb_target"] = probe_adb(serial)

    result["limitations"] = [
        "No measured DRAM/storage bandwidth, effective FLOP/s, or sustained thermal behavior — measure those separately with bounded target microbenchmarks.",
        "Missing probes are unknown, not proof of absent hardware.",
        "VMs/containers/sandboxes may hide physical devices or ISA extensions.",
    ]

    payload = json.dumps(result, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
