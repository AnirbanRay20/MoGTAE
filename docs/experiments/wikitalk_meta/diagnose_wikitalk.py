import os
import json
import shutil
import psutil
import numpy as np

OUT = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\results\wikitalk_only"
NPZ = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\processed_datasets\track1_adapted\Wiki-Talk_injected.npz"

vm = psutil.virtual_memory()
try:
    sw = psutil.swap_memory()
    sw_total, sw_free, sw_pct = round(sw.total / 1e9, 2), round(sw.free / 1e9, 2), sw.percent
except Exception:
    sw_total, sw_free, sw_pct = None, None, None
d = shutil.disk_usage("D:\\")

print("=== SYSTEM RESOURCES ===")
print(f"RAM total={vm.total/1e9:.2f} GB | avail={vm.available/1e9:.2f} GB | used={vm.percent}%")
print(f"Swap total={sw_total} GB | free={sw_free} GB | used={sw_pct}%")
print(f"Disk D total={d.total/1e9:.1f} GB | free={d.free/1e9:.1f} GB")
print(f"Logical CPUs: {os.cpu_count()}")

print("\n=== WIKI-TALK NPZ VALIDATION ===")
z = np.load(NPZ)
n = int(z["num_nodes"])
eu = z["edge_u"]
ev = z["edge_v"]
x = z["features"]
y = z["y"]
str_y = z["str_y"]
attr_y = z["attr_y"]

val = {
    "system": {
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb": round(vm.available / 1e9, 2),
        "ram_used_pct": vm.percent,
        "swap_total_gb": sw_total,
        "swap_free_gb": sw_free,
        "disk_d_free_gb": round(d.free / 1e9, 1),
        "logical_cpus": os.cpu_count(),
        "cuda_available": False,
    },
    "npz_validation": {
        "path": NPZ,
        "file_size_mb": round(os.path.getsize(NPZ) / 1e6, 2),
        "keys": list(z.keys()),
        "num_nodes": n,
        "edge_u_dtype": str(eu.dtype),
        "num_unique_undirected_edges": int(len(eu)),
        "num_directed_bidirectional_edges": int(2 * len(eu)),
        "min_node_id": int(min(eu.min(), ev.min())),
        "max_node_id": int(max(eu.max(), ev.max())),
        "int32_overflow_risk_nodes": bool(n >= 2**31 - 1),
        "int32_overflow_risk_edges": bool(2 * len(eu) >= 2**31 - 1),
        "self_loops": int((eu == ev).sum()),
        "non_canonical_pairs": int((eu > ev).sum()),
        "features_shape": list(x.shape),
        "features_dtype": str(x.dtype),
        "features_all_finite": bool(np.isfinite(x).all()),
        "features_nan_count": int(np.isnan(x).sum()),
        "features_inf_count": int(np.isinf(x).sum()),
        "y_sum": int(y.sum()),
        "y_rate": float(y.mean()),
        "str_y_sum": int(str_y.sum()),
        "attr_y_sum": int(attr_y.sum()),
        "str_attr_overlap": int(((str_y == 1) & (attr_y == 1)).sum()),
    },
    "memory_estimates_gb": {
        "dense_adj_float32_one_view_tb": round((n * n * 4) / 1e12, 2),
        "gadam_feats_mb": round((n * x.shape[1] * 4) / 1e6, 1),
        "gadam_h_64_mb": round((n * 64 * 4) / 1e6, 1),
        "vgod_h_128_gb": round((n * 128 * 4) / 1e9, 2),
        "vgod_covconv_msg_tensor_128_gb": round((2 * len(eu) + n) * 128 * 4 / 1e9, 2),
        "gradate_python_adj_dicts_est_gb": round((2 * len(eu) * 80 + n * 256) / 1e9, 2),
    },
}

print(json.dumps(val, indent=2))
with open(os.path.join(OUT, "wikitalk_system_validation.json"), "w", encoding="utf-8") as f:
    json.dump(val, f, indent=2)
