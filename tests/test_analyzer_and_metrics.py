"""Tests for M6 metrics (V6.1), alias expansion (V6.2), paired aggregation (V6.3), duplicate conflicts (A4), and figures (V6.5)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from analyze_results import analyze_final_results, generate_pilot_validation_figure
from src.metrics import aggregate_mean_sd, compute_paired_deltas, compute_robustness_drops
from src.runner import enumerate_unique_cells
from src.storage import write_run_record_atomic


def test_v61_metric_fixtures_negative_drop_zero_denom_and_ddof1() -> None:
    abs_drop, rel_drop = compute_robustness_drops(0.90, 0.80)
    assert abs_drop == pytest.approx(10.0)
    assert rel_drop == pytest.approx(11.11111111111111)

    d_rf, d_rank = compute_paired_deltas(acc_rf=0.86, acc_mlp=0.80, acc_random=0.81)
    assert d_rf == pytest.approx(6.0)
    assert d_rank == pytest.approx(5.0)

    # Negative degradation (improvement under noise) must be preserved without clipping.
    neg_abs, neg_rel = compute_robustness_drops(0.80, 0.85)
    assert neg_abs == pytest.approx(-5.0)
    assert neg_rel == pytest.approx(-6.25)

    # Zero denominator -> relative drop NA (None).
    z_abs, z_rel = compute_robustness_drops(0.0, 0.50)
    assert z_abs == pytest.approx(0.0 - 50.0)
    assert z_rel is None

    # ddof=1 sample SD; n=1 returns sd=None (NA).
    agg_3 = aggregate_mean_sd([0.80, 0.82, 0.84])
    assert agg_3["n"] == 3
    assert agg_3["mean"] == pytest.approx(0.82)
    assert agg_3["sd"] == pytest.approx(0.02)

    agg_1 = aggregate_mean_sd([0.90])
    assert agg_1["n"] == 1
    assert agg_1["mean"] == pytest.approx(0.90)
    assert agg_1["sd"] is None


def _write_synthetic_final_record(
    raw_dir: Path,
    *,
    run_id: str,
    exp: str,
    ds: str,
    model: str,
    cond: str,
    seed: int,
    test_acc: float,
    env_id: str = "env_cpu",
    phase: str = "final",
    d0: int = 26,
) -> None:
    mult = {"N0": 0.0, "N25": 0.25, "N50": 0.50, "N100": 1.0}[cond]
    dn = 0 if mult == 0 else int((d0 * mult + 0.9999) // 1) if cond != "N100" else d0
    if cond == "N25":
        dn = (d0 + 3) // 4
    elif cond == "N50":
        dn = (d0 + 1) // 2
    k = d0 if exp == "E2" else int((0.7 * d0 + 0.9999) // 1)
    if exp == "E1" and model in ("rf_filter", "random_selection"):
        sel_orig = k - 1
        sel_noise = 0
    elif exp == "E2" and model in ("rf_filter", "random_selection") and dn > 0:
        sel_orig = d0 - 2
        sel_noise = 2
    else:
        sel_orig = d0
        sel_noise = dn

    row = {
        "run_id": run_id,
        "experiment": exp,
        "dataset": ds,
        "openml_id": {"pol": 44122, "MiniBooNE": 44128, "jannis": 45021}[ds],
        "model": model,
        "condition": cond,
        "noise_ratio": mult,
        "n_original_features": d0,
        "n_noise_features": dn,
        "n_selected_features": k if model in ("rf_filter", "random_selection") else d0 + dn,
        "n_train": 7036 if ds == "pol" else 10000,
        "repeat_seed": seed,
        "split_seed": 42,
        "subsample_seed": 43,
        "noise_seed": "NA" if dn == 0 else "tr=1;val=2;te=3",
        "model_seed": 111,
        "selector_seed": 222 if model in ("rf_filter", "random_selection") else None,
        "split_id": f"split_{ds}",
        "val_accuracy": test_acc + 0.01,
        "val_macro_f1": test_acc,
        "test_accuracy": test_acc if phase == "final" else None,
        "test_macro_f1": test_acc - 0.01 if phase == "final" else None,
        "test_roc_auc": min(0.99, test_acc + 0.03) if phase == "final" else None,
        "selector_time": 1.5 if model == "rf_filter" else 0.0,
        "train_time": 2.0,
        "total_fit_time": 3.5 if model == "rf_filter" else 2.0,
        "epochs_run": 20 if model != "xgboost" else None,
        "best_epoch": 15 if model != "xgboost" else None,
        "n_params": 10000 if model != "xgboost" else None,
        "selected_original_count": sel_orig,
        "selected_noise_count": sel_noise,
        "config_id": "cfg_frozen123",
        "git_commit": "commit_abc",
        "environment_id": env_id,
        "device": "cpu",
        "status": "success",
        "notes": "synthetic_final",
    }
    meta = {
        "phase": phase,
        "status": "success",
        "scientific_cell_key": f"cell_{exp}_{ds}_{cond}_{model}_{seed}",
        "execution_key": f"exec_{run_id}",
        "attempt_id": 1,
        "dataset_snapshot_id": f"snap_{ds}",
        "actual_noise_ratio": dn / d0,
        "cpu_threads": 4,
    }
    write_run_record_atomic(raw_dir / f"{run_id}.csv", raw_dir / f"{run_id}.meta.json", row, meta, phase=phase)


def test_v62_to_v65_tier3_synthetic_analyzer_e1_isolation_and_figures(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    manifest_path = tmp_path / "freeze_manifest.json"
    datasets = ["pol", "MiniBooNE", "jannis"]
    d0_map = {"pol": 26, "MiniBooNE": 50, "jannis": 54}
    seeds = [42, 21, 84]

    manifest = {
        "config_id": "cfg_frozen123",
        "approved_datasets": datasets,
        "approved_seeds": seeds,
        "approved_environments": ["env_cpu"],
        "dataset_snapshots": {ds: f"snap_{ds}" for ds in datasets},
        "split_ids": {ds: f"split_{ds}" for ds in datasets},
        "git_commit": "commit_abc",
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    for cell in enumerate_unique_cells(datasets, seeds):
        ds = cell["dataset"]
        exp = cell["experiment"]
        cond = cell["condition"]
        model = cell["model"]
        seed = cell["repeat_seed"]

        if exp == "E1":
            # Wildly different E1 score to prove E2 drop does NOT use E1 baseline!
            acc = 0.50 if model == "rf_filter" else 0.72
        elif model == "xgboost":
            acc = 0.95
        elif model == "mlp":
            acc = {"N0": 0.90, "N25": 0.87, "N50": 0.84, "N100": 0.80}[cond]
        elif model == "rf_filter":
            acc = {"N25": 0.89, "N50": 0.88, "N100": 0.86}[cond]
        else:
            acc = {"N25": 0.85, "N50": 0.83, "N100": 0.81}[cond]

        _write_synthetic_final_record(
            raw_dir,
            run_id=f"{ds}_{exp}_{model}_{cond}_seed{seed}",
            exp=exp,
            ds=ds,
            model=model,
            cond=cond,
            seed=seed,
            test_acc=acc,
            d0=d0_map[ds],
        )

    # Inject a pilot record inside raw_dir -> analyzer must exclude it!
    _write_synthetic_final_record(
        raw_dir,
        run_id="pol_E2_mlp_N0_seed42_pilot_intruder",
        exp="E2",
        ds="pol",
        model="mlp",
        cond="N0",
        seed=42,
        test_acc=0.10,
        phase="pilot",
    )

    res = analyze_final_results(manifest_path, raw_dir, out_dir)
    assert res["n_unique_records"] == 144
    assert res["n_alias_rows"] == 36
    assert res["n_logical_rows"] == 180

    # Check E2 drop for pol N100 rf_filter: E2/N0 alias is 0.90 (NOT E1 0.50!), N100 is 0.86 -> drop = 4.0 pp!
    with (out_dir / "summary" / "summary_e2.csv").open("r", encoding="utf-8") as f:
        e2_rows = list(csv.DictReader(f))
    pol_rf_n100 = [r for r in e2_rows if r["dataset"] == "pol" and r["condition"] == "N100" and r["model"] == "rf_filter"][0]
    assert float(pol_rf_n100["abs_drop_pp_mean"]) == pytest.approx(4.0)
    assert int(pol_rf_n100["n_valid"]) == 3

    # Check paired comparisons for pol N100: Delta_RF = 6.0 pp, Delta_Ranking = 5.0 pp.
    with (out_dir / "summary" / "paired_comparisons.csv").open("r", encoding="utf-8") as f:
        paired = list(csv.DictReader(f))
    pol_p = [r for r in paired if r["experiment"] == "E2" and r["dataset"] == "pol" and r["condition"] == "N100"][0]
    assert float(pol_p["delta_rf_pp_mean"]) == pytest.approx(6.0)
    assert float(pol_p["delta_ranking_pp_mean"]) == pytest.approx(5.0)

    # Aliases must NOT count toward compute total (108 non-RF * 2.0s + 36 RF * 3.5s = 342.0s).
    assert res["total_compute_seconds_excl_aliases"] == pytest.approx(108 * 2.0 + 36 * 3.5)

    for fig_name in ("fig1_e1_clean_comparison.png", "fig2_e2_noise_robustness.png", "fig3_selector_diagnostics.png"):
        fig_path = out_dir / "figures" / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 1000


def test_a4_duplicate_executions_same_and_cross_env_and_missing_source(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    manifest_path = tmp_path / "freeze_manifest.json"
    manifest = {
        "config_id": "cfg_frozen123",
        "approved_datasets": ["pol"],
        "approved_seeds": [42, 21],
        "approved_environments": ["env_cpu_a", "env_cpu_b"],
        "dataset_snapshots": {"pol": "snap_pol"},
        "split_ids": {"pol": "split_pol"},
        "git_commit": "commit_abc",
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Seed 42: complete, EXCEPT we inject duplicate executions for (E2, N100, mlp):
    # - same-environment duplicate in env_cpu_a
    # - cross-environment duplicate in env_cpu_b
    for cell in enumerate_unique_cells(["pol"], [42]):
        _write_synthetic_final_record(
            raw_dir,
            run_id=f"pol_{cell['experiment']}_{cell['model']}_{cell['condition']}_seed42__a01",
            exp=cell["experiment"],
            ds="pol",
            model=cell["model"],
            cond=cell["condition"],
            seed=42,
            test_acc=0.90,
            env_id="env_cpu_a",
        )
    # Same-env duplicate
    _write_synthetic_final_record(
        raw_dir,
        run_id="pol_E2_mlp_N100_seed42__a02",
        exp="E2",
        ds="pol",
        model="mlp",
        cond="N100",
        seed=42,
        test_acc=0.80,
        env_id="env_cpu_a",
    )
    # Cross-env duplicate
    _write_synthetic_final_record(
        raw_dir,
        run_id="pol_E2_mlp_N100_seed42__envb",
        exp="E2",
        ds="pol",
        model="mlp",
        cond="N100",
        seed=42,
        test_acc=0.70,
        env_id="env_cpu_b",
    )

    # Seed 21: omit E2/N0 mlp to verify missing alias source is reported, NOT fabricated.
    for cell in enumerate_unique_cells(["pol"], [21]):
        if cell["experiment"] == "E2" and cell["condition"] == "N0" and cell["model"] == "mlp":
            continue
        _write_synthetic_final_record(
            raw_dir,
            run_id=f"pol_{cell['experiment']}_{cell['model']}_{cell['condition']}_seed21__a01",
            exp=cell["experiment"],
            ds="pol",
            model=cell["model"],
            cond=cell["condition"],
            seed=21,
            test_acc=0.88,
            env_id="env_cpu_a",
        )

    res = analyze_final_results(manifest_path, raw_dir, out_dir)
    # Duplicates excluded -> 16 (seed 42) + 15 (seed 21) = 31 unique records (NOT 33!).
    assert res["n_unique_records"] == 31
    # Seed 42 has 4 aliases; Seed 21 misses E2/N0 mlp so only E1/N0 xgboost aliases (1 alias) -> 5 aliases total.
    assert res["n_alias_rows"] == 5

    with (out_dir / "summary" / "missing_and_conflicts_report.csv").open("r", encoding="utf-8") as f:
        issues = list(csv.DictReader(f))
    issue_types = {r["issue_type"] for r in issues}
    assert "cross_environment_duplicate" in issue_types
    assert "missing_unique_cell" in issue_types
    assert "missing_alias_source" in issue_types

    # Test same-environment-only duplicate detection too.
    raw_same = tmp_path / "raw_same"
    for idx in (1, 2):
        _write_synthetic_final_record(
            raw_same,
            run_id=f"pol_E2_mlp_N0_seed42__a0{idx}",
            exp="E2",
            ds="pol",
            model="mlp",
            cond="N0",
            seed=42,
            test_acc=0.90,
            env_id="env_cpu_a",
        )
    res_same = analyze_final_results(manifest_path, raw_same, tmp_path / "out_same")
    assert res_same["n_unique_records"] == 1
    with (tmp_path / "out_same" / "summary" / "missing_and_conflicts_report.csv").open("r", encoding="utf-8") as f:
        same_issues = {r["issue_type"] for r in csv.DictReader(f)}
    assert "same_environment_duplicate" in same_issues


def test_isolated_pilot_validation_figure(tmp_path: Path) -> None:
    pilot_csv = tmp_path / "pilot_summary_pol_seed42.csv"
    with pilot_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "condition", "val_accuracy"])
        w.writeheader()
        for m in ("xgboost", "mlp", "rf_filter", "random_selection"):
            w.writerow({"model": m, "condition": "N0", "val_accuracy": 0.95})
            w.writerow({"model": m, "condition": "N100", "val_accuracy": 0.91})
    out_fig = generate_pilot_validation_figure(pilot_csv, tmp_path / "pilot_out")
    assert out_fig.exists() and "validation_only" in out_fig.name
