"""Integration tests for registries, rescued ANIMATE scripts, and canonical datasets."""
import hashlib
from pathlib import Path
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_baseline_registry_complete():
    reg = yaml.safe_load((ROOT / "baselines/registry.yaml").read_text(encoding="utf-8"))
    baselines = reg["baselines"]
    assert set(baselines.keys()) == {"gadam", "gradate", "nlgad", "vgod", "dominant", "cola", "animate"}
    for mid, info in baselines.items():
        assert len(info["commit"]) == 40
        for r in info["runners"]:
            assert (ROOT / r).exists(), f"Missing runner {r} for {mid}"


def test_animate_scripts_rescued():
    for fn in ["animate_sampler.py", "run_animate_gpu.py", "hardware_check.py", "generate_reports.py"]:
        assert (ROOT / "baselines/animate" / fn).exists()


def test_track1_canonical_datasets_if_present():
    d = ROOT / "datasets/processed/track1_adapted"
    files = list(d.glob("*_injected.npz"))
    if not files:
        pytest.skip("External Track 1 .npz datasets not present in clean clone.")
    assert len(files) == 4
    reg = yaml.safe_load((ROOT / "datasets/registry.yaml").read_text(encoding="utf-8"))["datasets"]
    for did, info in reg.items():
        if info["track"] != "track1":
            continue
        p = ROOT / info["processed_npz"]
        h = hashlib.sha256(p.read_bytes()).hexdigest().upper()
        assert h == info["processed_sha256"], f"SHA-256 mismatch for {did}"
        z = np.load(p, allow_pickle=True)
        x_key = "features" if "features" in z.files else ("x" if "x" in z.files else "X")
        y_key = "y" if "y" in z.files else "label"
        assert z[x_key].shape == (info["nodes"], info["features"])
        assert np.isfinite(z[x_key]).all()
        assert int(np.sum(z[y_key])) == info["anomalies"]
