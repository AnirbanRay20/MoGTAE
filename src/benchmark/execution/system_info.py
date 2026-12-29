"""Dynamic hardware & environment detector for MoGTAE."""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[3]


def _get_ram_gb() -> tuple[float | None, float | None]:
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return round(m.ullTotalPhys / 1024**3, 2), round(m.ullAvailPhys / 1024**3, 2)
    return None, None


def detect_system_info() -> Dict[str, Any]:
    ram_total, ram_avail = _get_ram_gb()
    disk = shutil.disk_usage(str(ROOT))
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "cpu_model": platform.processor() or "Unknown",
        "cpu_logical_threads": os.cpu_count(),
        "ram_total_gb": ram_total,
        "ram_available_gb": ram_avail,
        "disk_free_gb": round(disk.free / 1024**3, 2),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "gpu_model": None,
        "vram_total_gb": None,
        "vram_available_gb": None,
        "nvidia_driver": None,
        "cuda_available": False,
        "torch_version": None,
        "torch_cuda_version": None,
        "recommended_device": "cpu",
        "git_commit": None,
    }
    try:
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["torch_cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["gpu_model"] = props.name
            info["vram_total_gb"] = round(total_b / 1024**3, 2)
            info["vram_available_gb"] = round(free_b / 1024**3, 2)
            info["recommended_device"] = "cuda:0"
    except Exception:
        pass
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        if smi:
            info["nvidia_driver"] = smi.splitlines()[0].strip()
    except Exception:
        pass
    return info


def resolve_device(requested: str = "auto") -> str:
    req = requested.lower()
    if req == "cpu":
        return "cpu"
    if req in ("cuda", "gpu", "cuda:0"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available on this host.")
        return "cuda:0"
    # auto
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
