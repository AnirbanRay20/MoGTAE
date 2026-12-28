"""Hardware, CUDA, PyG, and environment verification for ANIMATE GPU Track 1."""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime

import psutil
import torch
import torch_geometric

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_ROOT = os.path.join(WORKSPACE, "results", "ANIMATE_GPU_Track1")
os.makedirs(OUT_ROOT, exist_ok=True)

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Runtime:", torch.version.cuda)
print("CUDA Device Count:", torch.cuda.device_count())
assert torch.cuda.is_available(), "CUDA is unavailable"

gpu_list = []
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    cap = torch.cuda.get_device_capability(i)
    vram_gb = props.total_memory / 1024**3
    print("Device:", i)
    print("GPU:", torch.cuda.get_device_name(i))
    print("Capability:", cap)
    print("VRAM:", vram_gb, "GB")
    gpu_list.append({
        "index": i,
        "name": torch.cuda.get_device_name(i),
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "multi_processor_count": props.multi_processor_count,
        "total_vram_gb": round(vram_gb, 3),
        "total_vram_mib": round(props.total_memory / 1024**2, 2),
    })

device = torch.device("cuda:0")
x = torch.randn(1024, 1024, device=device)
y = torch.randn(1024, 1024, device=device)
z = torch.matmul(x, y)
torch.cuda.synchronize()
print("CUDA computation successful:", z.device)

# Verify selected CUDA device is NVIDIA RTX 4050
assert "4050" in torch.cuda.get_device_name(0), f"Unexpected CUDA device: {torch.cuda.get_device_name(0)}"

# Small PyG GPU graph operation test
from torch_geometric.nn import GCNConv
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long, device=device)
node_x = torch.randn(3, 8, device=device)
conv = GCNConv(8, 4).to(device)
out = conv(node_x, edge_index)
torch.cuda.synchronize()
print("PyG GPU graph op successful:", torch_geometric.__version__, out.shape, out.device)

nvsmi = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
vm = psutil.virtual_memory()

report = {
    "timestamp": datetime.now().isoformat(),
    "os": platform.platform(),
    "python_version": sys.version,
    "python_executable": sys.executable,
    "pytorch_version": torch.__version__,
    "torch_geometric_version": torch_geometric.__version__,
    "cuda_available": True,
    "cuda_runtime": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(),
    "selected_device": "cuda:0",
    "gpus": gpu_list,
    "cpu_physical_cores": psutil.cpu_count(logical=False),
    "cpu_logical_cores": psutil.cpu_count(logical=True),
    "system_ram_total_gb": round(vm.total / 1024**3, 2),
    "system_ram_available_gb": round(vm.available / 1024**3, 2),
    "system_ram_used_pct": vm.percent,
    "disk_c_free_gb": round(psutil.disk_usage("C:\\").free / 1024**3, 2),
    "disk_d_free_gb": round(psutil.disk_usage("D:\\").free / 1024**3, 2),
    "pyg_gpu_test": "PASS",
    "cuda_matmul_test": "PASS",
}

with open(os.path.join(OUT_ROOT, "hardware_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

with open(os.path.join(OUT_ROOT, "environment_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"=== ANIMATE GPU Environment Report ===\nTimestamp: {report['timestamp']}\n")
    f.write(f"Python: {sys.version}\nExecutable: {sys.executable}\n")
    f.write(f"PyTorch: {torch.__version__}\nCUDA Runtime: {torch.version.cuda}\n")
    f.write(f"torch_geometric: {torch_geometric.__version__}\n\n")
    f.write("=== nvidia-smi ===\n" + nvsmi + "\n\n")
    f.write("=== pip freeze ===\n" + pip_freeze + "\n")

print("Saved hardware_report.json and environment_report.txt to", OUT_ROOT)
