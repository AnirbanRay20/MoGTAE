"""Recompute evaluation metrics strictly post-hoc from saved anomaly score files or verify stored metrics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from evaluate_metrics import compute_all_metrics  # noqa: E402

DATASET_NPZ = {
    "blogcatalog-88k": "datasets/processed/track1_adapted/BlogCatalog_injected.npz",
    "email-enron": "datasets/processed/track1_adapted/Email-Enron_injected.npz",
    "epinions": "datasets/processed/track1_adapted/Epinions_injected.npz",
    "wiki-talk": "datasets/processed/track1_adapted/Wiki-Talk_injected.npz",
    "blogcatalog-5k": "datasets/processed/track2_adapted/BlogCatalog.npz",
    "books": "datasets/processed/track2_adapted/books.npz",
    "disney": "datasets/processed/track2_adapted/disney.npz",
    "reddit": "datasets/processed/track2_adapted/reddit.npz",
}


def find_score_file(model: str, dataset: str, seed: int) -> Path | None:
    ds_map = {"blogcatalog-88k": "BlogCatalog", "email-enron": "Email-Enron", "epinions": "Epinions", "wiki-talk": "Wiki-Talk"}
    ds_name = ds_map.get(dataset, dataset)
    candidates = [
        ROOT / f"local_archive/large_model_artifacts/{model}/{ds_name}/anomaly_scores/seed_{seed}_scores.npy",
        ROOT / f"local_archive/large_model_artifacts/{model}/{ds_name}/anomaly_scores/seed_{seed}_scores.csv",
        ROOT / f"local_archive/large_model_artifacts/{model}/{ds_name}/anomaly_scores/scores_seed{seed}.csv",
        ROOT / f"local_archive/large_model_artifacts/{model}/{ds_name}/anomaly_scores.csv",
    ]
    if dataset == "wiki-talk":
        if model == "vgod":
            candidates.append(ROOT / f"local_archive/large_model_artifacts/vgod/wikitalk_exact/VGOD_Wiki-Talk_scores_seed{seed}.npy")
        candidates.append(ROOT / f"local_archive/large_model_artifacts/wikitalk_only/scores/{model.upper()}_{ds_name}_scores_seed{seed}.npy")
    for c in candidates:
        if c.exists():
            return c
    base = ROOT / f"local_archive/large_model_artifacts/{model}/{ds_name}"
    if base.exists():
        hits = sorted(base.rglob(f"*seed_{seed}*score*")) + sorted(base.rglob(f"*score*seed{seed}*"))
        if hits:
            return hits[0]
    return None


def load_scores(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).reshape(-1)
    df = pd.read_csv(path)
    for col in ("anomaly_score", "score", "scores"):
        if col in df.columns:
            return df[col].to_numpy(dtype=np.float64)
    return df.iloc[:, -1].to_numpy(dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved per-node anomaly scores against canonical labels.")
    parser.add_argument("--model", required=True, help="Model id (e.g. cola, animate, dominant, vgod).")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_NPZ.keys()), help="Dataset id.")
    parser.add_argument("--seed", type=int, default=1, help="Seed number.")
    parser.add_argument("--scores-file", type=Path, default=None, help="Explicit path to .npy or .csv score file.")
    args = parser.parse_args()

    npz_path = ROOT / DATASET_NPZ[args.dataset]
    if not npz_path.exists():
        print(f"ERROR: Canonical dataset not found: {npz_path}", file=sys.stderr)
        return 1

    score_path = args.scores_file or find_score_file(args.model.lower(), args.dataset, args.seed)
    if score_path is None or not score_path.exists():
        print(f"No saved score file found for {args.model}/{args.dataset}/seed{args.seed}.")
        return 1

    data = np.load(npz_path, allow_pickle=True)
    y = data["y"] if "y" in data.files else data["label"]
    str_y = data["str_y"] if "str_y" in data.files else None
    attr_y = data["attr_y"] if "attr_y" in data.files else None
    scores = load_scores(score_path)

    metrics = compute_all_metrics(y, scores, str_y=str_y, attr_y=attr_y)
    print(f"Evaluated: {score_path.relative_to(ROOT)}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
