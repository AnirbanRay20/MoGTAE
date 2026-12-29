"""Automated integration tests for the unified 10-model benchmark package and main.py CLI."""
import subprocess
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark.adapters.registry import MODEL_REGISTRY
from benchmark.datasets.loader import DATASET_SPECS, load_canonical_dataset
from benchmark.execution.system_info import detect_system_info


def test_model_registry_has_10_families():
    assert set(MODEL_REGISTRY.keys()) == {
        "gadam", "gradate", "nlgad", "vgod", "dominant",
        "cola", "animate", "anemone", "done", "prem",
    }
    assert MODEL_REGISTRY["anemone"]["variant_t1"] != MODEL_REGISTRY["animate"]["variant_t1"]


def test_system_info_returns_required_keys():
    info = detect_system_info()
    for k in ("os", "cpu_logical_threads", "ram_total_gb", "python_version", "cuda_available", "recommended_device"):
        assert k in info


def test_label_isolation_in_loader():
    graph, labels = load_canonical_dataset("disney", verify_hash=False)
    assert not hasattr(graph, "y")
    assert not hasattr(graph, "str_y")
    assert len(labels.y) == graph.num_nodes == DATASET_SPECS["disney"]["nodes"]


def test_configs_exist_for_all_10_models_and_system():
    for m in MODEL_REGISTRY:
        p = ROOT / f"configs/models/{m}.yaml"
        assert p.exists(), f"Missing {p}"
        assert yaml.safe_load(p.read_text(encoding="utf-8")) is not None
    for s in ("auto", "cpu", "cuda", "low_memory"):
        assert (ROOT / f"configs/system/{s}.yaml").exists()


def test_main_cli_lightweight_commands():
    for args in (["list-models"], ["list-datasets"], ["plan", "--track", "all"]):
        rc = subprocess.call([sys.executable, str(ROOT / "main.py")] + args, stdout=subprocess.DEVNULL)
        assert rc == 0, f"main.py {' '.join(args)} failed with {rc}"


def test_historical_contribution_preserved():
    assert (ROOT / "contributions/anemone_done_prem/README.md").exists()
    csvs = list((ROOT / "contributions/anemone_done_prem/results").glob("*.csv"))
    assert len(csvs) == 6
