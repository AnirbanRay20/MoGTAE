"""Regression & integrity tests for consolidated 10-family master results."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MR = pd.read_csv(ROOT / "results/master/MASTER_RESULTS.csv")
PS = pd.read_csv(ROOT / "results/master/PER_SEED_RESULTS.csv")

T1_DS = ["blogcatalog-88k", "email-enron", "epinions", "wiki-talk"]
T2_DS = ["blogcatalog-5k", "books", "disney", "reddit"]
EXPECTED_BASELINES = {
    "gadam", "gradate", "nlgad", "vgod", "dominant",
    "cola", "animate", "anemone", "done", "prem",
}


def test_counts_and_no_duplicates():
    assert set(MR["model_id"].unique()) == EXPECTED_BASELINES | {"mogtae-v2"}
    assert len(PS) == 606
    assert int(PS.duplicated(subset=["track", "dataset_id", "model_id", "seed"]).sum()) == 0
    assert int((MR["execution_status"] == "Completed").sum()) == 80
    assert int((MR["execution_status"] == "Pending integration").sum()) == 8
    assert int((MR["execution_status"] == "N/E — Not executed").sum()) == 0
    assert int(MR[MR["execution_status"] == "Completed"]["successful_runs"].sum()) == len(PS)


def test_single_run_sd_is_empty():
    single = MR[(MR["execution_status"] == "Completed") & (MR["successful_runs"] == 1)]
    assert len(single) > 0
    assert single["auroc_sd"].isna().all()
    assert single["auprc_sd"].isna().all()
    assert single["best_f1_sd"].isna().all()


def test_no_fabricated_mogtae_metrics():
    mog = MR[MR["model_id"] == "mogtae-v2"]
    assert len(mog) == 8
    assert mog["auroc_mean"].isna().all()
    assert (mog["successful_runs"] == 0).all()


def test_full_node_coverage_and_finite_scores():
    done = MR[MR["execution_status"] == "Completed"]
    assert (done["non_finite_scores"] == 0).all()
    assert (done["node_coverage"] == 100.0).all()
    wt = done[done["dataset_id"] == "wiki-talk"]
    assert len(wt) == 10
    assert (wt["node_count"] == 2394385).all()


def test_json_matches_csv():
    js = json.loads((ROOT / "results/master/MASTER_RESULTS.json").read_text(encoding="utf-8"))
    assert js["summary"]["executed_model_dataset_cells"] == 80
    assert js["summary"]["total_per_seed_runs"] == 606
    assert len(js["records"]) == len(MR)


def test_track1_and_track2_descriptive_integrity():
    # Track 1: all 10 families complete; CoLA retains highest observed mean across 16/16 comparisons
    wins = 0
    for ds in T1_DS:
        sub_all = MR[(MR["dataset_id"] == ds) & (MR["execution_status"] == "Completed")]
        assert len(sub_all) == 10
        for mk in ["auroc_mean", "auprc_mean", "ap_mean", "best_f1_mean"]:
            if sub_all.loc[sub_all[mk].idxmax(), "model_id"] == "cola":
                wins += 1
    assert wins == 16

    # Track 2: all 10 families complete; every metric lies in valid [0, 1] bounds
    for ds in T2_DS:
        sub_all = MR[(MR["dataset_id"] == ds) & (MR["execution_status"] == "Completed")]
        assert len(sub_all) == 10
        for mk in ["auroc_mean", "auprc_mean", "ap_mean", "best_f1_mean"]:
            assert (sub_all[mk] >= 0.0).all() and (sub_all[mk] <= 1.0).all()

    # CoLA / Books known tied-score saturation check (transparent regression marker)
    cb = MR[(MR["dataset_id"] == "books") & (MR["model_id"] == "cola")].iloc[0]
    assert abs(float(cb["auroc_mean"]) - 0.5) < 1e-6
    assert abs(float(cb["auprc_mean"]) - 0.5099) < 1e-3
    assert abs(float(cb["ap_mean"]) - 0.0197) < 1e-3
