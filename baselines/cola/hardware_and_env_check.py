"""Record hardware, environment, and CUDA verification reports for results/CoLA/."""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime

import psutil
import torch

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_ROOT = os.path.join(WORKSPACE, "results", "CoLA")
os.makedirs(OUT_ROOT, exist_ok=True)

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Version:", torch.version.cuda)

gpu_info = {}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print("GPU Count:", torch.cuda.device_count())
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("GPU Properties:", props)
    print("GPU Memory:", props.total_memory / 1024**3, "GB")
    gpu_info = {
        "cuda_available": True,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "total_vram_gb": round(props.total_memory / 1024**3, 3),
        "total_vram_mib": round(props.total_memory / 1024**2, 2),
        "free_vram_mib_at_check": round(free_b / 1024**2, 2),
        "selected_device": "cuda:0",
    }
else:
    gpu_info = {"cuda_available": False, "cuda_version": None}

try:
    nvsmi = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
except Exception as e:
    nvsmi = f"nvidia-smi error: {e}"

try:
    nvsmi_driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu,power.limit", "--format=csv,noheader"],
        text=True,
    ).strip()
except Exception:
    nvsmi_driver = ""

try:
    import dgl
    dgl_ver = dgl.__version__
except Exception as e:
    dgl_ver = f"Not installed ({e})"

vm = psutil.virtual_memory()
disk_c = psutil.disk_usage("C:\\")
disk_d = psutil.disk_usage("D:\\")

hw_report = {
    "timestamp": datetime.now().isoformat(),
    "os": platform.platform(),
    "python_version": sys.version,
    "python_executable": sys.executable,
    "pytorch_version": torch.__version__,
    "dgl_version": dgl_ver,
    "gpu": gpu_info,
    "nvidia_smi_summary": nvsmi_driver,
    "cpu_physical_cores": psutil.cpu_count(logical=False),
    "cpu_logical_cores": psutil.cpu_count(logical=True),
    "system_ram_total_gb": round(vm.total / 1024**3, 2),
    "system_ram_available_gb": round(vm.available / 1024**3, 2),
    "disk_c_free_gb": round(disk_c.free / 1024**3, 2),
    "disk_d_free_gb": round(disk_d.free / 1024**3, 2),
    "notes": [
        "Integrated AMD Radeon 740M Graphics is explicitly bypassed; cuda:0 targets the discrete NVIDIA GeForce RTX 4050 Laptop GPU.",
        "Original CoLA (TrustAGI-Lab/CoLA) README pins DGL==0.4.0 (2019, Python 3.7, CUDA 9/10). CoLA/model.py uses ZERO DGL APIs; DGL was only used for dgl.contrib.sampling.random_walk_with_restart (removed in DGL 0.5+). Replaced with exact CSR RWR sampler in CoLA_GPU/cola_sampler.py.",
    ],
}

with open(os.path.join(OUT_ROOT, "hardware_report.json"), "w", encoding="utf-8") as f:
    json.dump(hw_report, f, indent=2)

# Write environment_report.txt with pip freeze + nvidia-smi
pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
with open(os.path.join(OUT_ROOT, "environment_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"=== CoLA GPU Environment Report ===\nTimestamp: {hw_report['timestamp']}\n")
    f.write(f"Python: {sys.version}\nExecutable: {sys.executable}\n")
    f.write(f"PyTorch: {torch.__version__}\nCUDA Available: {torch.cuda.is_available()}\nCUDA Version: {torch.version.cuda}\n")
    f.write(f"DGL: {dgl_ver}\n\n")
    f.write("=== nvidia-smi ===\n")
    f.write(nvsmi + "\n\n")
    f.write("=== pip freeze ===\n")
    f.write(pip_freeze + "\n")

print("Wrote hardware_report.json and environment_report.txt to", OUT_ROOT)
