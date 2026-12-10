#!/usr/bin/env python3
"""Read-only hardware, accelerator, and build-toolchain probe (local + optional --adb Android or --ssh remote target).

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
        "rustc", "cargo", "nvcc", "hipcc", "vulkaninfo", "clinfo", "trtexec",
        "adb", "fastboot", "ssh", "xcodebuild", "xcrun", "nsys", "ncu", "perf",
        "hexagon-clang", "qnn-context-binary-generator",
        "llama-server", "llama-cli", "llama-bench", "ollama", "lms",
        "vllm", "sglang",
    ]
    found = {}
    for t in tools:
        loc = shutil.which(t)
        if loc:
            found[t] = loc
    env_keys = [
        "ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_SDK_ROOT", "ANDROID_HOME",
        "HEXAGON_SDK_ROOT", "QNN_SDK_ROOT", "CUDA_PATH", "CUDA_HOME",
        "ROCM_PATH", "VULKAN_SDK", "INTEL_OPENVINO_DIR",
    ]
    env_found = {k: os.environ[k] for k in env_keys if os.environ.get(k)}

    extra = {}
    if platform.system() == "Windows":
        vswhere = (
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        )
        if vswhere.exists():
            extra["vs_installations"] = run([str(vswhere), "-all", "-property", "installationPath"])
        for lib_name, lib_path in [
            ("nvcuda_driver_ptx_jit", Path(r"C:\Windows\System32\nvcuda.dll")),
            ("vulkan_loader", Path(r"C:\Windows\System32\vulkan-1.dll")),
            ("directml", Path(r"C:\Windows\System32\DirectML.dll")),
        ]:
            if lib_path.exists():
                extra[lib_name] = str(lib_path)
    if shutil.which("rustc"):
        r = run(["rustc", "--print", "cfg", "-C", "target-cpu=native"])
        if r.get("status") == "ok":
            feats = [
                line.split('"')[1]
                for line in r["output"].splitlines()
                if 'target_feature="' in line
            ]
            extra["native_cpu_features"] = feats
    return {"binaries": found, "sdk_env": env_found, "extra": extra}


def probe_windows_cpu_topology():
    """Detect physical cores, SMT, processor groups (>64 CPUs), and hybrid P-core vs E-core masks on Windows."""
    if platform.system() != "Windows":
        return None
    try:
        import ctypes
        import ctypes.wintypes as wt
        import struct

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        length = wt.DWORD(0)
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(length))
        if not length.value:
            return {"status": "failed"}
        buf = ctypes.create_string_buffer(length.value)
        if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(length)):
            return {"status": "failed", "error": str(ctypes.get_last_error())}

        cores = []
        offset = 0
        idx = 0
        groups_seen = set()
        while offset < length.value:
            _rel, size = struct.unpack_from("<II", buf, offset)
            # PROCESSOR_RELATIONSHIP: Flags(1), EfficiencyClass(1), Reserved(20), GroupCount(2), GroupMask[GroupCount]
            flags, eff_class = struct.unpack_from("<BB", buf, offset + 8)
            group_count = struct.unpack_from("<H", buf, offset + 8 + 22)[0]
            group_masks = []
            cpus = []
            for g in range(max(1, group_count)):
                g_off = offset + 8 + 24 + g * 16
                if g_off + 16 > offset + size:
                    break
                mask, grp = struct.unpack_from("<QH", buf, g_off)
                groups_seen.add(grp)
                group_masks.append({"group": grp, "mask_hex": hex(mask)})
                cpus.extend(grp * 64 + i for i in range(64) if (mask >> i) & 1)
            cores.append({
                "core": idx,
                "efficiency_class": eff_class,
                "smt": bool(flags & 1),
                "logical_cpus": cpus,
                "group_masks": group_masks,
            })
            idx += 1
            offset += size

        max_eff = max((c["efficiency_class"] for c in cores), default=0)
        min_eff = min((c["efficiency_class"] for c in cores), default=0)
        is_hybrid = max_eff > min_eff
        p_cpus = [cpu for c in cores if c["efficiency_class"] == max_eff for cpu in c["logical_cpus"]]
        p_phys_cpus = [c["logical_cpus"][0] for c in cores if c["efficiency_class"] == max_eff and c["logical_cpus"]]
        e_cpus = [cpu for c in cores if c["efficiency_class"] < max_eff for cpu in c["logical_cpus"]] if is_hybrid else []
        out = {
            "status": "ok",
            "processor_groups": sorted(groups_seen),
            "is_hybrid": is_hybrid,
            "physical_cores": len(cores),
            "p_core_logical_cpus": p_cpus,
            "p_core_physical_cpus": p_phys_cpus,
            "e_core_logical_cpus": e_cpus,
            "cores": cores,
        }
        if len(groups_seen) <= 1 and all(cpu < 64 for cpu in p_cpus):
            out["p_core_all_affinity_mask"] = hex(sum(1 << cpu for cpu in p_cpus))
            out["p_core_physical_affinity_mask"] = hex(sum(1 << cpu for cpu in p_phys_cpus))
        return out
    except Exception as e:
        return {"status": "error", "error": str(e)}


def probe_adb(serial=None):
    if not shutil.which("adb"):
        return {"status": "unavailable", "error": "adb not in PATH"}
    devices = run(["adb", "devices", "-l"], timeout=10)
    if devices.get("status") != "ok":
        return {"status": "failed", "devices": devices}

    attached = [
        line.split()[0]
        for line in devices.get("output", "").splitlines()[1:]
        if line.strip() and "\t" not in line.split()[0] and "device" in line.split()[1:2]
    ]
    if not serial and len(attached) > 1:
        return {
            "status": "failed",
            "error": f"Multiple adb devices attached ({attached}); pass --adb <serial> explicitly.",
            "devices": devices,
        }
    if not serial and len(attached) == 0:
        return {"status": "failed", "error": "No online adb device found.", "devices": devices}

    base = ["adb"] + (["-s", serial] if serial else [])

    def sh(cmd):
        return run(base + ["shell", cmd], timeout=12)

    props = sh(
        "for p in ro.product.model ro.product.device ro.board.platform ro.soc.model "
        "ro.soc.manufacturer ro.hardware ro.product.cpu.abi ro.product.cpu.abilist "
        "ro.build.version.release ro.build.version.sdk ro.config.low_ram "
        "ro.lmk.critical ro.lmk.low ro.lmk.medium; do echo \"$p=$(getprop $p)\"; done"
    )
    soc = sh(
        "for f in /sys/devices/soc0/soc_id /sys/devices/soc0/family /sys/devices/soc0/machine /sys/devices/soc0/revision; do "
        "[ -r \"$f\" ] && echo \"$(basename $f)=$(cat $f 2>/dev/null)\"; done"
    )
    cpuinfo = sh("cat /proc/cpuinfo")
    meminfo = sh("cat /proc/meminfo")
    storage = sh("df -k /data/local/tmp /data 2>/dev/null")
    accel_nodes = sh(
        "ls -la /dev/adsprpc* /dev/cdsprpc* /dev/kgsl* /dev/mali* /dev/dri* "
        "/vendor/lib64/libcdsprpc.so /vendor/lib64/libOpenCL.so /vendor/lib64/libvulkan.so "
        "/vendor/lib64/*Qnn* /vendor/lib64/*Htp* 2>&1"
    )
    gpu_gles = sh("dumpsys SurfaceFlinger 2>/dev/null | grep -i -E 'GLES|Vulkan' | head -n 10")
    cpu_topology = sh(
        "for c in /sys/devices/system/cpu/cpu[0-9]*; do "
        "f=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo ?); "
        "cap=$(cat $c/cpu_capacity 2>/dev/null || echo ?); "
        "p=$(cat $c/regs/identification/midr_el1 2>/dev/null || echo ?); "
        "echo \"$(basename $c): max_khz=$f cap=$cap midr=$p\"; done"
    )
    thermals = sh(
        "for z in /sys/class/thermal/thermal_zone*; do "
        "t=$(cat $z/type 2>/dev/null); v=$(cat $z/temp 2>/dev/null); "
        "echo \"$t=$v\"; done | head -n 40"
    )
    return {
        "status": "ok",
        "serial": serial or (attached[0] if attached else "default"),
        "devices": devices,
        "properties": props,
        "soc0": soc,
        "cpu_topology": cpu_topology,
        "cpuinfo": cpuinfo,
        "meminfo": meminfo,
        "storage": storage,
        "accelerator_nodes_and_libs": accel_nodes,
        "gpu_gles": gpu_gles,
        "thermals": thermals,
    }


def probe_ssh(target: str):
    if not shutil.which("ssh"):
        return {"status": "unavailable", "error": "ssh not in PATH"}

    def sh(cmd, timeout=15):
        return run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target, cmd], timeout=timeout)

    uname = sh("uname -a")
    if uname.get("status") != "ok":
        return {"status": "failed", "target": target, "uname": uname}

    return {
        "status": "ok",
        "target": target,
        "uname": uname,
        "lscpu": sh("lscpu -J 2>/dev/null || lscpu"),
        "meminfo": sh("cat /proc/meminfo 2>/dev/null || vm_stat 2>/dev/null"),
        "numa": sh("numactl -H 2>/dev/null || true"),
        "cpu_hybrid_and_gov": sh(
            "echo \"core=$(cat /sys/devices/cpu_core/cpus 2>/dev/null)\"; "
            "echo \"atom=$(cat /sys/devices/cpu_atom/cpus 2>/dev/null)\"; "
            "head -n 1 /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true"
        ),
        "storage": sh("lsblk -o NAME,TYPE,SIZE,ROTA,TRAN 2>/dev/null; df -h / 2>/dev/null"),
        "accelerators_pci": sh("lspci -nn 2>/dev/null | grep -i -E 'vga|3d|display|accel|npu|neural' || true"),
        "accel_devs": sh("ls -la /dev/dri /dev/accel /dev/kfd 2>&1 || true"),
        "nvidia": sh(
            "nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap,pcie.link.gen.max,pcie.link.width.max,power.limit --format=csv,noheader 2>/dev/null || true"
        ),
        "rocm": sh("rocm-smi --showproductname --showmeminfo vram 2>/dev/null || true"),
        "toolchains": sh("for t in clang gcc g++ cmake ninja cargo nvcc hipcc llama-server vllm sglang python3; do command -v $t 2>/dev/null; done"),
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
    p.add_argument(
        "--ssh",
        default=None,
        help="Also probe a remote Linux/SBC/server host via passwordless ssh (e.g. user@host)",
    )
    a = p.parse_args()

    disk = shutil.disk_usage(a.disk_path)
    osname = platform.system()
    scope_parts = ["host"]
    if a.adb is not None:
        scope_parts.append("adb target")
    if a.ssh:
        scope_parts.append(f"ssh:{a.ssh}")
    result = {
        "schema": 3,
        "scope": " + ".join(scope_parts) if len(scope_parts) > 1 else "local execution environment; confirm physical target",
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
        probes["numa"] = run(["numactl", "-H"])
        probes["cpu_hybrid_and_gov"] = run([
            "sh", "-c",
            "echo core=$(cat /sys/devices/cpu_core/cpus 2>/dev/null); "
            "echo atom=$(cat /sys/devices/cpu_atom/cpus 2>/dev/null); "
            "for c in /sys/devices/system/cpu/cpu[0-9]*; do "
            "cap=$(cat $c/cpu_capacity 2>/dev/null); gov=$(cat $c/cpufreq/scaling_governor 2>/dev/null); "
            "mf=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null); "
            "[ -n \"$cap$gov$mf\" ] && echo \"$(basename $c): cap=$cap gov=$gov max_khz=$mf\"; done | head -n 64",
        ])
        probes["power_supply"] = run([
            "sh", "-c",
            "for p in /sys/class/power_supply/*; do echo \"$(basename $p): type=$(cat $p/type 2>/dev/null) status=$(cat $p/status 2>/dev/null) online=$(cat $p/online 2>/dev/null)\"; done 2>/dev/null",
        ])
    elif osname == "Windows":
        shell = "powershell" if shutil.which("powershell") else "pwsh"
        ps_cmds = {
            "cpu": "Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L2CacheSize,L3CacheSize | ConvertTo-Json -Compress",
            "memory": "Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory,TotalVirtualMemorySize,FreeVirtualMemory | ConvertTo-Json -Compress",
            "memory_perf": "Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory | Select-Object AvailableMBytes,CacheBytes,StandbyCacheNormalPriorityBytes,StandbyCacheReserveBytes,ModifiedPageListBytes | ConvertTo-Json -Compress",
            "gpu": "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM,Status | ConvertTo-Json -Compress",
            # True 64-bit VRAM size from registry (Win32_VideoController.AdapterRAM wraps at 4 GiB!)
            "gpu_vram_64bit": (
                "Get-ItemProperty 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue "
                "| Where-Object { $_.DriverDesc } "
                "| Select-Object DriverDesc, @{n='qwMemorySizeMB';e={if($_.'HardwareInformation.qwMemorySize'){[math]::Round($_.'HardwareInformation.qwMemorySize'/1MB)}else{$null}}} "
                "| ConvertTo-Json -Compress"
            ),
            "npu": (
                "Get-PnpDevice -Class ComputeAccelerator -ErrorAction SilentlyContinue "
                "| Select-Object FriendlyName,Status,Manufacturer | ConvertTo-Json -Compress"
            ),
            "power": (
                "$plan=(powercfg /getactivescheme 2>$null); "
                "$batt=(Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object BatteryStatus,EstimatedChargeRemaining); "
                "[pscustomobject]@{active_scheme=$plan; battery=$batt} | ConvertTo-Json -Compress"
            ),
            "storage": "Get-CimInstance Win32_DiskDrive | Select-Object Model,InterfaceType,MediaType,Size | ConvertTo-Json -Compress",
        }
        for name, cmd in ps_cmds.items():
            probes[name] = run([shell, "-NoProfile", "-NonInteractive", "-Command", cmd])
        probes["cpu_topology"] = probe_windows_cpu_topology()
    elif osname == "Darwin":
        # Query sysctl keys individually so Intel Macs do not fail on missing Apple-Silicon keys
        sysctl_keys = (
            "hw.model hw.memsize hw.physicalcpu hw.logicalcpu "
            "hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu "
            "hw.l1dcachesize hw.l2cachesize "
            "hw.optional.arm.FEAT_DotProd hw.optional.arm.FEAT_I8MM "
            "hw.optional.arm.FEAT_BF16 hw.optional.arm.FEAT_SME "
            "machdep.cpu.brand_string machdep.cpu.features machdep.cpu.leaf7_features"
        )
        probes["sysctl"] = run(["sh", "-c", f"for k in {sysctl_keys}; do sysctl \"$k\" 2>/dev/null; done"])
        probes["gpu"] = run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=25)
        probes["memory_pressure"] = run(["vm_stat"])
        probes["power"] = run(["pmset", "-g", "batt"])

    probes["nvidia"] = run([
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap,clocks.max.mem,clocks.max.sm,pcie.link.gen.max,pcie.link.width.max,power.limit",
        "--format=csv,noheader",
    ])
    probes["rocm"] = run(["rocminfo"])
    probes["vulkan"] = run(["vulkaninfo", "--summary"])
    probes["opencl"] = run(["clinfo", "-l"])

    if a.adb is not None:
        serial = None if a.adb == "__DEFAULT__" else a.adb
        result["adb_target"] = probe_adb(serial)
    if a.ssh:
        result["ssh_target"] = probe_ssh(a.ssh)

    result["limitations"] = [
        "No measured DRAM/storage bandwidth, effective FLOP/s, or sustained thermal behavior — measure those separately with bounded target microbenchmarks.",
        "Missing probes are unknown, not proof of absent hardware.",
        "VMs/containers/sandboxes may hide physical devices or ISA extensions.",
    ]

    payload = json.dumps(result, indent=2)
    if a.out and str(a.out) != "-":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
