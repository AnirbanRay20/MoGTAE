"""Regression & integrity tests for consolidated master results."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MR = pd.read_csv(ROOT / "results/master/MASTER_RESULTS.csv")
PS = pd.read_csv(ROOT / "results/master/PER_SEED_RESULTS.csv")


def test_counts_and_no_duplicates():
    assert len(PS) == 290
    assert int(PS.duplicated(subset=["track", "dataset_id", "model_id", "seed"]).sum()) == 0
    assert int((MR["execution_status"] == "Completed").sum()) == 44
    assert int((MR["execution_status"] == "Pending integration").sum()) == 8
    assert int((MR["execution_status"] == "N/E — Not executed").sum()) == 12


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


def test_json_matches_csv():
    js = json.loads((ROOT / "results/master/MASTER_RESULTS.json").read_text(encoding="utf-8"))
    assert js["summary"]["executed_model_dataset_cells"] == 44
    assert js["summary"]["total_per_seed_runs"] == 290
    assert len(js["records"]) == len(MR)


def test_key_descriptive_findings():
    # CoLA leads 16/16 Track 1 dataset x metric comparisons
    t1_ds = ["blogcatalog-88k", "email-enron", "epinions", "wiki-talk"]
    wins = 0
    for ds in t1_ds:
        for mk in ["auroc_mean", "auprc_mean", "ap_mean", "best_f1_mean"]:
            sub = MR[(MR["dataset_id"] == ds) & (MR["execution_status"] == "Completed")]
            if sub.loc[sub[mk].idxmax(), "model_id"] == "cola":
                wins += 1
    assert wins == 16

    # GADAM leads 11/12 Track 2 comparisons (GRADATE leads Reddit Best F1)
    t2_ds = ["blogcatalog-5k", "books", "disney", "reddit"]
    g_wins = 0
    for ds in t2_ds:
        for mk in ["auroc_mean", "auprc_mean", "best_f1_mean"]:
            sub = MR[(MR["dataset_id"] == ds) & (MR["execution_status"] == "Completed")]
            best_m = sub.loc[sub[mk].idxmax(), "model_id"]
            if best_m == "gadam":
                g_wins += 1
            if ds == "reddit" and mk == "best_f1_mean":
                assert best_m == "gradate"
    assert g_wins == 11
