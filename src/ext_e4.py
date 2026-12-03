"""Extended Study Block E4 (Feature Budget Sensitivity): Core EV4.1 audit, ranking slicing, smoke test, final runner, and analyzer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.config import (
    collect_environment_metadata,
    compute_canonical_hash,
    compute_config_sha256,
    compute_effective_model_config_hash,
    compute_execution_key,
    compute_scientific_cell_key,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
)
from src.data import (
    apply_duplicate_policy,
    build_holdout_bundle,
    build_training_bundle,
    compute_dataframe_snapshot_sha256,
    encode_binary_target,
    fetch_openml_dataset,
    get_dataset_policy,
)
from src.ext_config import (
    build_block_e4_freeze_scope,
    compute_ext_execution_key,
    compute_ext_scientific_cell_key,
    compute_subset_id,
    load_extension_config,
    resolve_safe_extension_path,
    to_repo_relative_posix,
    validate_extension_freeze_manifest,
    verify_split_manifest_integrity,
)
from src.feature_selection import apply_selected_features, select_random_features
from src.metrics import (
    aggregate_mean_sd,
    compute_paired_deltas,
    compute_selection_diagnostics,
)
from src.models import evaluate_model, train_mlp
from src.noise import (
    compute_actual_noise_ratio,
    compute_dn,
    generate_split_noise_pool,
    inject_noise_split,
    inject_training_bundle_noise,
)
from src.preprocessing import preprocess_training_bundle, transform_features
from src.storage import (
    CANONICAL_CSV_COLUMNS,
    next_attempt_id,
    write_csv_atomic,
    write_environment_manifest,
    write_failed_run_atomic,
    write_json_atomic,
    write_run_record_atomic,
    write_selected_features_atomic,
)

E4_NON_BLOCKING_ISSUE_TYPES: frozenset[str] = frozenset({
    "missing_unique_cell",
    "failed_or_incomplete_excluded",
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_block_e4(cfg: dict[str, Any]) -> str:
    if cfg.get("study") != "extended" or cfg.get("study_block") != "e4":
        raise ValueError(
            f"Expected Block E4 config, got study={cfg.get('study')!r}, study_block={cfg.get('study_block')!r}."
        )
    return str(cfg["paths"]["output_root"])


def _resolve_repo_rel_or_abs(root: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (root / p)


def _is_portable_rel_str(path_str: Any) -> bool:
    if not isinstance(path_str, str) or not path_str.strip():
        return False
    if path_str.startswith(("/", "\\", "~")) or ":" in path_str:
        return False
    if PureWindowsPath(path_str).is_absolute() or PurePosixPath(path_str).is_absolute():
        return False
    return ".." not in Path(path_str).parts


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "" or val == "NA":
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "" or val == "NA":
        return None
    return int(float(val))


def _sanitize_slug(text: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in text.strip())
    return cleaned or "default"


def compute_e4_k(d0: int, dn: int, budget_ratio: float) -> int:
    """Compute fixed E4 feature budget k = ceil(q * (d0 + dn))."""
    if d0 <= 0 or dn < 0:
        raise ValueError(f"Invalid d0={d0}, dn={dn}.")
    total_dim = int(d0) + int(dn)
    q = float(budget_ratio)
    if not (0.0 < q <= 1.0):
        raise ValueError(f"budget_ratio must be in (0, 1], got {q}.")
    return min(total_dim, max(1, int(math.ceil(q * total_dim))))


def format_budget_tag(budget_ratio: float) -> str:
    """Format canonical integer-percent budget tag such as q25, q50, q75."""
    return f"q{int(round(float(budget_ratio) * 100)):02d}"


def expected_mlp_n_params(input_dim: int, hidden_dims: Sequence[int]) -> int:
    """Compute exact trainable scalar parameter count for TabularMLP."""
    total = 0
    prev = int(input_dim)
    for h in hidden_dims:
        h_int = int(h)
        total += prev * h_int + h_int
        prev = h_int
    total += prev * 1 + 1
    return total


def enumerate_e4_new_cells(
    cfg: dict[str, Any],
    d0_map: dict[str, int],
    datasets: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    budget_ratios: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Enumerate new E4 cells (excluding reused 50% anchor budget) in deterministic order."""
    ds_list = [str(d) for d in (datasets if datasets is not None else cfg["datasets"].keys())]
    seed_list = [int(s) for s in (seeds if seeds is not None else cfg["seeds"]["repeat_seeds"])]
    anchor_q = float(cfg["e4"]["anchor_budget_ratio"])
    all_new_q = [float(r) for r in cfg["e4"]["budget_ratios"] if abs(float(r) - anchor_q) > 1e-9]
    q_list = [float(r) for r in (budget_ratios if budget_ratios is not None else all_new_q)]
    for q in q_list:
        if abs(q - anchor_q) <= 1e-9 or not any(abs(q - aq) <= 1e-9 for aq in all_new_q):
            raise ValueError(f"Invalid E4 new budget_ratio={q!r}; allowed non-anchor ratios={all_new_q}.")

    cond = str(cfg["e4"]["condition"])
    models = [str(m) for m in cfg["e4"]["models"]]
    out: list[dict[str, Any]] = []
    for ds in ds_list:
        d0 = int(d0_map[ds])
        dn = compute_dn(d0, cond)
        for q in q_list:
            k = compute_e4_k(d0, dn, q)
            for model in models:
                for seed in seed_list:
                    out.append({
                        "dataset": ds,
                        "condition": cond,
                        "budget_ratio": float(q),
                        "budget_tag": format_budget_tag(q),
                        "d0": d0,
                        "dn": dn,
                        "k": k,
                        "model": model,
                        "repeat_seed": int(seed),
                    })
    return out


def enumerate_e4_source_budget_anchors(
    cfg: dict[str, Any],
    d0_map: dict[str, int],
) -> list[dict[str, Any]]:
    """Enumerate the 18 Core E2/N100 50%-budget anchor rows."""
    ds_list = [str(d) for d in cfg["datasets"].keys()]
    seed_list = [int(s) for s in cfg["seeds"]["repeat_seeds"]]
    cond = str(cfg["e4"]["condition"])
    anchor_q = float(cfg["e4"]["anchor_budget_ratio"])
    out: list[dict[str, Any]] = []
    for ds in ds_list:
        d0 = int(d0_map[ds])
        dn = compute_dn(d0, cond)
        k = compute_e4_k(d0, dn, anchor_q)
        for model in cfg["e4"]["models"]:
            for seed in seed_list:
                out.append({
                    "dataset": ds,
                    "condition": cond,
                    "budget_ratio": anchor_q,
                    "budget_tag": format_budget_tag(anchor_q),
                    "d0": d0,
                    "dn": dn,
                    "k": k,
                    "model": str(model),
                    "repeat_seed": int(seed),
                })
    return out


def enumerate_e4_full_mlp_references(
    cfg: dict[str, Any],
    d0_map: dict[str, int],
) -> list[dict[str, Any]]:
    """Enumerate the 9 Core E2/N100 full-input MLP reference rows (separate from 54 budget rows)."""
    cond = str(cfg["e4"]["condition"])
    out: list[dict[str, Any]] = []
    for ds in cfg["datasets"].keys():
        d0 = int(d0_map[ds])
        dn = compute_dn(d0, cond)
        for seed in cfg["seeds"]["repeat_seeds"]:
            out.append({
                "dataset": str(ds),
                "condition": cond,
                "budget_ratio": 1.0,
                "budget_tag": "full_100",
                "d0": d0,
                "dn": dn,
                "k": d0 + dn,
                "model": "mlp",
                "repeat_seed": int(seed),
            })
    return out


def _read_single_csv_row(csv_path: Path) -> tuple[dict[str, str] | None, str | None]:
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as exc:
        return None, str(exc)
    if len(rows) != 1 or tuple(rows[0].keys()) != CANONICAL_CSV_COLUMNS:
        return None, f"Invalid CSV row count={len(rows)} or columns"
    return rows[0], None


def _locate_unique_core_artifacts(
    dir_path: Path,
    pattern: str,
) -> tuple[list[Path], str | None]:
    if not dir_path.exists():
        return [], f"Directory does not exist: {dir_path}"
    matches = sorted(dir_path.glob(pattern))
    if len(matches) != 1:
        return matches, f"Expected exactly 1 file matching {pattern} in {dir_path}, found {len(matches)}"
    return matches, None


def audit_e4_core_sources(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    verify_actual_dataset_snapshots: bool = True,
    output_audit_path: Path | None = None,
) -> dict[str, Any]:
    """Run strict read-only EV4.1 equivalence audit across all 9 RF rankings, 18 50%-anchors, and 9 full-MLP references.

    Never reads holdout test features/labels or triggers test prediction/evaluation. Recomputes deterministic
    Gaussian noise seeds/fingerprints strictly from frozen split sizes and seed scheme v1.
    """
    _assert_block_e4(cfg)
    root = (repo_root or Path.cwd()).resolve()
    core_ref = cfg["core_reference"]
    issues: list[dict[str, Any]] = []
    affected_cells: set[tuple[str, int]] = set()
    affected_anchors: set[tuple[str, int]] = set()

    core_cfg_path = _resolve_repo_rel_or_abs(root, str(core_ref["core_config_path"]))
    core_fm_path = _resolve_repo_rel_or_abs(root, str(core_ref["core_freeze_manifest"]))
    core_raw_dir = _resolve_repo_rel_or_abs(root, str(core_ref["core_raw_dir"]))
    core_sel_dir = _resolve_repo_rel_or_abs(root, str(core_ref["core_selected_features_dir"]))
    core_manifests_dir = _resolve_repo_rel_or_abs(root, str(core_ref["core_manifests_dir"]))
    cache_dir = _resolve_repo_rel_or_abs(root, str(cfg["paths"]["data_cache"]))

    if not core_cfg_path.exists():
        issues.append({"issue_type": "missing_core_config", "detail": str(core_cfg_path)})
        core_cfg = None
        core_cfg_sha = None
    else:
        core_cfg = yaml.safe_load(core_cfg_path.read_text(encoding="utf-8"))
        if not isinstance(core_cfg, dict):
            issues.append({"issue_type": "invalid_core_config", "detail": str(core_cfg_path)})
            core_cfg = None
            core_cfg_sha = None
        else:
            core_cfg_sha = compute_config_sha256(core_cfg)
            if core_cfg_sha != str(core_ref["expected_core_config_sha256"]):
                issues.append({
                    "issue_type": "core_config_sha_mismatch",
                    "detail": f"actual={core_cfg_sha} != expected={core_ref['expected_core_config_sha256']}",
                })

    if not core_fm_path.exists():
        issues.append({"issue_type": "missing_core_freeze_manifest", "detail": str(core_fm_path)})
        core_fm = None
        core_fm_sha = None
    else:
        core_fm = json.loads(core_fm_path.read_text(encoding="utf-8"))
        core_fm_sha = _sha256_file(core_fm_path)
        if core_cfg_sha and core_fm.get("config_sha256") != core_cfg_sha:
            issues.append({
                "issue_type": "core_manifest_config_sha_mismatch",
                "detail": f"{core_fm.get('config_sha256')} != {core_cfg_sha}",
            })
        if core_fm.get("manifest_kind") not in (None, "core"):
            issues.append({
                "issue_type": "invalid_core_manifest_kind",
                "detail": f"Expected None or 'core', got {core_fm.get('manifest_kind')!r}",
            })

    if core_cfg is not None:
        if core_cfg.get("preprocessing") != cfg.get("preprocessing"):
            issues.append({"issue_type": "preprocessing_recipe_mismatch", "detail": "core != extension_e4"})
        if core_cfg.get("models", {}).get("mlp_training") != cfg.get("models", {}).get("mlp_training"):
            issues.append({"issue_type": "mlp_training_hyperparam_mismatch", "detail": "core != extension_e4"})
        if core_cfg.get("selection", {}).get("rf_pilot") != cfg.get("selection", {}).get("rf_final"):
            issues.append({"issue_type": "rf_config_mismatch", "detail": "core rf_pilot != extension_e4 rf_final"})
        for ds in cfg["datasets"].keys():
            c_mlp = core_cfg.get("models", {}).get("selected", {}).get(ds, {}).get("mlp")
            e_mlp = cfg.get("models", {}).get("selected", {}).get(ds, {}).get("mlp")
            if c_mlp != e_mlp:
                issues.append({"issue_type": "mlp_selected_hyperparam_mismatch", "dataset": ds, "detail": f"{c_mlp!r} != {e_mlp!r}"})

    datasets = [str(d) for d in cfg["datasets"].keys()]
    seeds = [int(s) for s in cfg["seeds"]["repeat_seeds"]]
    scheme = str(cfg["seed_scheme_version"])
    cond = str(cfg["e4"]["condition"])
    sel_exp_sem = str(cfg["e4"].get("selector_seed_experiment_semantic", "E2"))
    expected_cpu_threads = int(cfg["execution"]["cpu_threads"])

    dataset_provenance: dict[str, dict[str, Any]] = {}
    rf_rankings_map: dict[str, dict[str, Any]] = {}
    rf_anchors_map: dict[str, dict[str, Any]] = {}
    rand_anchors_map: dict[str, dict[str, Any]] = {}
    full_mlp_refs_map: dict[str, dict[str, Any]] = {}

    for ds in datasets:
        ds_cfg = cfg["datasets"][ds]
        split_path = core_manifests_dir / f"split_{ds}.json"
        pf_path = core_manifests_dir / f"preflight_{ds}.json"
        if not split_path.exists() or not pf_path.exists():
            issues.append({
                "issue_type": "missing_core_dataset_manifest",
                "dataset": ds,
                "detail": f"split_exists={split_path.exists()}, preflight_exists={pf_path.exists()}",
            })
            for s in seeds:
                affected_cells.add((ds, s))
                affected_anchors.add((ds, s))
            continue

        sp = json.loads(split_path.read_text(encoding="utf-8"))
        pf = json.loads(pf_path.read_text(encoding="utf-8"))
        try:
            sp_check = verify_split_manifest_integrity(sp, split_path=split_path)
        except Exception as exc:
            issues.append({"issue_type": "invalid_core_split_manifest", "dataset": ds, "detail": str(exc)})
            for s in seeds:
                affected_cells.add((ds, s))
                affected_anchors.add((ds, s))
            continue

        raw_sha = str(sp.get("raw_snapshot_sha256", ""))
        proc_sha = str(sp.get("processed_snapshot_sha256", sp.get("snapshot_sha256", "")))
        if not raw_sha or not proc_sha or pf.get("raw_snapshot_sha256") != raw_sha or pf.get("processed_snapshot_sha256") != proc_sha:
            issues.append({"issue_type": "core_manifest_snapshot_mismatch", "dataset": ds, "detail": f"split vs preflight"})
        if core_fm is not None:
            if proc_sha != core_fm.get("dataset_snapshots", {}).get(ds) or sp_check["split_id"] != core_fm.get("split_ids", {}).get(ds):
                issues.append({"issue_type": "core_freeze_manifest_dataset_mismatch", "dataset": ds, "detail": f"{sp_check['split_id']} / {proc_sha}"})

        # Strict jannis-only historical exception (E4-F6): pending_preflight -> none iff jannis, 0 drops, raw==proc, valid Core provenance.
        split_dup_policy = str(sp.get("duplicate_policy", ""))
        cfg_dup_policy = str(ds_cfg["duplicate_policy"])
        n_rows_dropped = int(sp.get("n_rows_dropped", 0))
        policy_note: str | None = None
        if split_dup_policy != cfg_dup_policy:
            core_jannis_valid = (
                ds == "jannis"
                and core_fm is not None
                and core_cfg is not None
                and core_cfg_sha == str(core_ref["expected_core_config_sha256"])
                and proc_sha == core_fm.get("dataset_snapshots", {}).get("jannis")
                and sp_check["split_id"] == core_fm.get("split_ids", {}).get("jannis")
            )
            if (
                split_dup_policy == "pending_preflight"
                and cfg_dup_policy == "none"
                and n_rows_dropped == 0
                and raw_sha == proc_sha
                and core_jannis_valid
            ):
                policy_note = (
                    "Core split manifest for jannis recorded historical 'pending_preflight' before D6-jannis approval ('none'); "
                    "zero rows dropped, raw_snapshot_sha256 == processed_snapshot_sha256, and Core frozen provenance verified."
                )
            else:
                issues.append({
                    "issue_type": "duplicate_policy_mismatch",
                    "dataset": ds,
                    "detail": f"split={split_dup_policy!r} != config={cfg_dup_policy!r} (dropped={n_rows_dropped})",
                })

        if verify_actual_dataset_snapshots:
            openml_id = int(ds_cfg["openml_id"])
            X_df, y_s, _ = fetch_openml_dataset(openml_id=openml_id, cache_dir=cache_dir)
            actual_raw_sha = compute_dataframe_snapshot_sha256(X_df, y_s)
            sentinel_val = float(ds_cfg.get("sentinel_value", -999.0))
            X_proc, y_proc, dedup_info = apply_duplicate_policy(
                X_df, y_s, duplicate_policy=cfg_dup_policy, sentinel_value=sentinel_val
            )
            actual_proc_sha = compute_dataframe_snapshot_sha256(X_proc, y_proc)
            if actual_raw_sha != raw_sha or actual_proc_sha != proc_sha:
                issues.append({
                    "issue_type": "actual_dataset_snapshot_mismatch",
                    "dataset": ds,
                    "detail": f"raw_eq={actual_raw_sha == raw_sha}, proc_eq={actual_proc_sha == proc_sha}",
                })
            expected_kept_ids = sorted(
                list(sp["train_full_original_row_ids"])
                + list(sp["val_original_row_ids"])
                + list(sp["test_original_row_ids"])
            )
            if list(int(x) for x in dedup_info["kept_original_row_ids"]) != expected_kept_ids:
                issues.append({
                    "issue_type": "kept_original_row_ids_mismatch",
                    "dataset": ds,
                    "detail": "Processed row IDs do not match core split partition.",
                })

        d0 = int(pf["n_features"])
        dn = compute_dn(d0, cond)
        subset_id = compute_subset_id(sp["train_used_original_row_ids"])
        counts = dict(sp_check["counts"])
        mlp_arch = cfg["models"]["selected"][ds]["mlp"]
        mlp_hash = compute_effective_model_config_hash("mlp", mlp_arch, cfg["models"]["mlp_training"])

        dataset_provenance[ds] = {
            "openml_id": int(ds_cfg["openml_id"]),
            "d0": d0,
            "dn_n100": dn,
            "raw_snapshot_sha256": raw_sha,
            "processed_snapshot_sha256": proc_sha,
            "preflight_manifest_sha256": _sha256_file(pf_path),
            "split_id": sp_check["split_id"],
            "split_manifest_sha256": sp_check["split_manifest_sha256"],
            "split_content_sha256": sp_check["split_content_sha256"],
            "subset_id": subset_id,
            "split_counts": counts,
            "duplicate_policy": cfg_dup_policy,
            "policy_equivalence_note": policy_note,
            "selected_mlp_candidate_id": str(mlp_arch["candidate_id"]),
            "effective_mlp_config_hash": mlp_hash,
        }

        core_approved_envs = set(core_fm.get("approved_environments", [])) if core_fm else set()
        core_cfg_id = str(core_fm.get("config_id", "")) if core_fm else ""
        core_git = str(core_fm.get("git_commit", "")) if core_fm else ""

        for seed in seeds:
            n_seeds = derive_noise_seeds(ds, seed, scheme_version=scheme)
            expected_fps: dict[str, str] = {}
            split_key_map = (("train", "n_train_used"), ("val", "n_val"), ("test", "n_test"))
            for sp_name, cnt_key in split_key_map:
                pool = generate_split_noise_pool(int(counts[cnt_key]), d0, int(n_seeds[sp_name]))
                Z = np.ascontiguousarray(pool[:, :dn], dtype=np.float64)
                expected_fps[sp_name] = hashlib.sha256(Z.tobytes()).hexdigest()[:16]

            for model_id in ("rf_filter", "random_selection", "mlp"):
                cell_tag = f"{ds}_seed{seed}"
                csv_matches, csv_err = _locate_unique_core_artifacts(
                    core_raw_dir, f"{ds}_E2_{model_id}_{cond}_seed{seed}__*.csv"
                )
                if csv_err or not csv_matches:
                    issues.append({
                        "issue_type": "missing_core_raw_csv",
                        "dataset": ds,
                        "model": model_id,
                        "seed": seed,
                        "detail": csv_err or "not found",
                    })
                    if model_id == "rf_filter":
                        affected_cells.add((ds, seed))
                    if model_id in ("rf_filter", "random_selection"):
                        affected_anchors.add((ds, seed))
                    continue

                csv_path = csv_matches[0]
                meta_path = csv_path.with_name(csv_path.stem + ".meta.json")
                if not meta_path.exists():
                    issues.append({"issue_type": "missing_core_sidecar", "dataset": ds, "model": model_id, "seed": seed, "detail": str(meta_path)})
                    if model_id == "rf_filter":
                        affected_cells.add((ds, seed))
                    if model_id in ("rf_filter", "random_selection"):
                        affected_anchors.add((ds, seed))
                    continue

                rec, row_err = _read_single_csv_row(csv_path)
                if row_err or rec is None:
                    issues.append({"issue_type": "invalid_core_csv", "dataset": ds, "model": model_id, "seed": seed, "detail": row_err})
                    continue
                meta = json.loads(meta_path.read_text(encoding="utf-8"))

                # Validate CSV & sidecar core provenance + recomputed Core identities (E4-F1).
                csv_sha = _sha256_file(csv_path)
                meta_sha = _sha256_file(meta_path)
                k_expected = d0 if model_id in ("rf_filter", "random_selection") else (d0 + dn)
                exp_model_seed = derive_model_seed(ds, seed, model_id, scheme_version=scheme)

                basic_errs: list[str] = []
                if rec.get("run_id") != csv_path.stem:
                    basic_errs.append(f"run_id={rec.get('run_id')!r} != {csv_path.stem!r}")
                if (
                    rec.get("experiment") != "E2"
                    or rec.get("condition") != cond
                    or rec.get("dataset") != ds
                    or rec.get("model") != model_id
                    or _to_int_or_none(rec.get("repeat_seed")) != seed
                    or _to_int_or_none(rec.get("openml_id")) != int(ds_cfg["openml_id"])
                ):
                    basic_errs.append("CSV cell coordinates or openml_id mismatch")
                if rec["status"] != "success" or meta.get("status") != "success" or meta.get("phase") != "final":
                    basic_errs.append(f"bad status/phase: {rec['status']}/{meta.get('status')}/{meta.get('phase')}")
                if rec["config_id"] != core_cfg_id or meta.get("freeze_manifest_config_sha256") != core_cfg_sha:
                    basic_errs.append("config_id or config_sha256 mismatch")
                if rec["git_commit"] != core_git:
                    basic_errs.append(f"git_commit {rec['git_commit']} != {core_git}")
                if core_approved_envs and rec["environment_id"] not in core_approved_envs:
                    basic_errs.append(f"env {rec['environment_id']} not approved")
                if _to_int_or_none(meta.get("cpu_threads")) != expected_cpu_threads:
                    basic_errs.append(f"cpu_threads={meta.get('cpu_threads')} != {expected_cpu_threads}")
                exp_core_cell = compute_scientific_cell_key(
                    experiment="E2",
                    dataset=ds,
                    dataset_snapshot_id=proc_sha,
                    condition=cond,
                    model=model_id,
                    repeat_seed=seed,
                    split_id=sp_check["split_id"],
                    config_id=core_cfg_id,
                )
                exp_core_exec = compute_execution_key(
                    identity_key=exp_core_cell,
                    phase="final",
                    git_commit=core_git,
                    environment_id=rec["environment_id"],
                    device=rec["device"],
                    cpu_threads=expected_cpu_threads,
                )
                if meta.get("scientific_cell_key") != exp_core_cell or meta.get("execution_key") != exp_core_exec:
                    basic_errs.append(
                        f"core key mismatch: cell={meta.get('scientific_cell_key')}!={exp_core_cell}, exec={meta.get('execution_key')}!={exp_exec_key if False else exp_core_exec}"
                    )
                if rec["split_id"] != sp_check["split_id"] or meta.get("dataset_snapshot_id") != proc_sha:
                    basic_errs.append("split_id or snapshot_id mismatch")
                if (
                    _to_int_or_none(rec["n_original_features"]) != d0
                    or _to_int_or_none(rec["n_noise_features"]) != dn
                    or _to_int_or_none(rec["n_selected_features"]) != k_expected
                    or _to_int_or_none(rec["n_train"]) != int(counts["n_train_used"])
                ):
                    basic_errs.append("dimension or n_train mismatch")
                if meta.get("noise_fingerprint") != expected_fps or meta.get("seed_stream_manifest", {}).get("noise") != n_seeds:
                    basic_errs.append("noise seed or fingerprint mismatch")
                if _to_int_or_none(meta.get("seed_stream_manifest", {}).get("model_seed")) != exp_model_seed or _to_int_or_none(rec["model_seed"]) != exp_model_seed:
                    basic_errs.append("model_seed mismatch")

                exp_params = expected_mlp_n_params(k_expected, mlp_arch["hidden_dims"])
                if _to_int_or_none(rec["n_params"]) != exp_params:
                    basic_errs.append(f"n_params={rec['n_params']} != {exp_params}")

                for m_col in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_roc_auc"):
                    mv = _to_float_or_none(rec.get(m_col))
                    if mv is None or not (0.0 <= mv <= 1.0):
                        basic_errs.append(f"invalid metric {m_col}={rec.get(m_col)!r}")

                if basic_errs:
                    issues.append({
                        "issue_type": "core_source_metadata_mismatch",
                        "dataset": ds,
                        "model": model_id,
                        "seed": seed,
                        "file": str(csv_path),
                        "detail": "; ".join(basic_errs),
                    })
                    if model_id == "rf_filter":
                        affected_cells.add((ds, seed))
                    if model_id in ("rf_filter", "random_selection"):
                        affected_anchors.add((ds, seed))
                    continue

                base_ref_entry = {
                    "source_study": "core",
                    "source_dataset": ds,
                    "source_experiment": "E2",
                    "source_condition": cond,
                    "source_model": model_id,
                    "source_repeat_seed": int(seed),
                    "source_run_id": str(rec["run_id"]),
                    "source_config_id": str(rec["config_id"]),
                    "source_config_sha256": str(meta["freeze_manifest_config_sha256"]),
                    "source_commit": str(rec["git_commit"]),
                    "source_environment_id": str(rec["environment_id"]),
                    "source_scientific_cell_key": str(meta["scientific_cell_key"]),
                    "source_execution_key": str(meta["execution_key"]),
                    "source_split_id": str(rec["split_id"]),
                    "source_subset_id": subset_id,
                    "source_dataset_snapshot_id": str(meta["dataset_snapshot_id"]),
                    "source_noise_fingerprint": dict(meta["noise_fingerprint"]),
                    "source_model_seed": int(exp_model_seed),
                    "source_csv_path": to_repo_relative_posix(csv_path, repo_root=root),
                    "source_csv_sha256": csv_sha,
                    "source_meta_path": to_repo_relative_posix(meta_path, repo_root=root),
                    "source_meta_sha256": meta_sha,
                    "d0": d0,
                    "dn": dn,
                    "k": k_expected,
                    "n_train": int(counts["n_train_used"]),
                    "n_params": exp_params,
                    "val_accuracy": float(rec["val_accuracy"]),
                    "val_macro_f1": float(rec["val_macro_f1"]),
                    "test_accuracy": float(rec["test_accuracy"]),
                    "test_macro_f1": float(rec["test_macro_f1"]),
                    "test_roc_auc": float(rec["test_roc_auc"]),
                    "selector_time": float(rec["selector_time"]),
                    "train_time": float(rec["train_time"]),
                    "total_fit_time": float(rec["total_fit_time"]),
                    "epochs_run": _to_int_or_none(rec["epochs_run"]),
                    "best_epoch": _to_int_or_none(rec["best_epoch"]),
                    "selected_original_count": int(rec["selected_original_count"]),
                    "selected_noise_count": int(rec["selected_noise_count"]),
                    "equivalence_status": "VERIFIED_EQUIVALENT",
                }

                if model_id == "mlp":
                    base_ref_entry["original_retention"] = 1.0
                    base_ref_entry["noise_rejection"] = 0.0
                    base_ref_entry["expected_random_retention"] = 1.0
                    base_ref_entry["expected_random_rejection"] = 0.0
                    full_mlp_refs_map[cell_tag] = base_ref_entry
                    continue

                # Selector checks for rf_filter & random_selection
                exp_sel_seed = derive_selector_seed(ds, seed, sel_exp_sem, cond, model_id, scheme_version=scheme)
                if _to_int_or_none(rec["selector_seed"]) != exp_sel_seed or _to_int_or_none(meta.get("seed_stream_manifest", {}).get("selector_seed")) != exp_sel_seed:
                    issues.append({"issue_type": "core_selector_seed_mismatch", "dataset": ds, "model": model_id, "seed": seed, "detail": f"expected {exp_sel_seed}"})
                    if model_id == "rf_filter":
                        affected_cells.add((ds, seed))
                    affected_anchors.add((ds, seed))
                    continue

                sel_raw_str = str(meta.get("selected_features_path", ""))
                sel_path_meta = _resolve_repo_rel_or_abs(root, sel_raw_str)
                sel_matches, sel_err = _locate_unique_core_artifacts(
                    core_sel_dir, f"{ds}_E2_{model_id}_{cond}_seed{seed}__*.json"
                )
                if sel_err or not sel_matches or not sel_path_meta.exists() or sel_matches[0].resolve() != sel_path_meta.resolve():
                    issues.append({
                        "issue_type": "core_selected_features_path_mismatch",
                        "dataset": ds,
                        "model": model_id,
                        "seed": seed,
                        "detail": sel_err or f"{sel_path_meta} != {sel_matches}",
                    })
                    if model_id == "rf_filter":
                        affected_cells.add((ds, seed))
                    affected_anchors.add((ds, seed))
                    continue

                sel_path = sel_matches[0]
                sel_sha = _sha256_file(sel_path)
                sj = json.loads(sel_path.read_text(encoding="utf-8"))
                sel_errs: list[str] = []
                if sj.get("run_id") != rec["run_id"] or sj.get("dataset") != ds or sj.get("experiment") != "E2" or sj.get("condition") != cond or sj.get("selector") != model_id:
                    sel_errs.append("selection identity mismatch")
                if _to_int_or_none(sj.get("selector_seed")) != exp_sel_seed or _to_int_or_none(sj.get("d0")) != d0 or _to_int_or_none(sj.get("dn")) != dn or _to_int_or_none(sj.get("k")) != d0:
                    sel_errs.append("selection dims/seed mismatch")

                indices = sj.get("selected_indices")
                n_total_feats = d0 + dn
                if (
                    not isinstance(indices, list)
                    or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
                    or len(indices) != d0
                    or len(set(indices)) != d0
                    or indices != sorted(indices)
                    or (indices and (indices[0] < 0 or indices[-1] >= n_total_feats))
                ):
                    sel_errs.append("invalid selected_indices")
                else:
                    diag = compute_selection_diagnostics(indices, d0=d0, dn=dn)
                    if (
                        _to_int_or_none(rec["selected_original_count"]) != diag["selected_original_count"]
                        or _to_int_or_none(rec["selected_noise_count"]) != diag["selected_noise_count"]
                        or sj.get("diagnostics", {}).get("selected_original_count") != diag["selected_original_count"]
                        or sj.get("diagnostics", {}).get("selected_noise_count") != diag["selected_noise_count"]
                        or meta.get("diagnostics", {}).get("selected_original_count") != diag["selected_original_count"]
                    ):
                        sel_errs.append("selection diagnostics mismatch across CSV/meta/JSON")

                if model_id == "rf_filter":
                    ranking = sj.get("rf_ranking_indices")
                    importances = sj.get("rf_importances")
                    if (
                        not isinstance(ranking, list)
                        or not all(isinstance(i, int) and not isinstance(i, bool) for i in ranking)
                        or len(ranking) != n_total_feats
                        or sorted(ranking) != list(range(n_total_feats))
                    ):
                        sel_errs.append("rf_ranking_indices is not a complete permutation of 0..d0+dn-1")
                    elif (
                        not isinstance(importances, list)
                        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0 for v in importances)
                        or len(importances) != n_total_feats
                    ):
                        sel_errs.append("rf_importances contains non-finite/negative/missing values")
                    elif not sel_errs:
                        imp_arr = np.asarray(importances, dtype=np.float64)
                        idx_arr = np.arange(n_total_feats, dtype=np.int64)
                        expected_ranking = np.lexsort((idx_arr, -imp_arr)).tolist()
                        if ranking != expected_ranking:
                            sel_errs.append("rf_ranking_indices violates descending-importance + ascending-index tie-break")
                        if sorted(ranking[:d0]) != indices:
                            sel_errs.append("selected_indices != sorted(rf_ranking_indices[:d0])")
                else:
                    regen = select_random_features(n_total_feats, d0, exp_sel_seed)
                    if list(regen.selected_indices) != list(indices or []):
                        sel_errs.append("Core Random Selection top-d0 cannot be bit-exact reproduced from selector_seed")

                if sel_errs:
                    issues.append({
                        "issue_type": "core_selector_equivalence_failed",
                        "dataset": ds,
                        "model": model_id,
                        "seed": seed,
                        "file": str(sel_path),
                        "detail": "; ".join(sel_errs),
                    })
                    if model_id == "rf_filter":
                        affected_cells.add((ds, seed))
                    affected_anchors.add((ds, seed))
                    continue

                diag_ok = compute_selection_diagnostics(indices, d0=d0, dn=dn)
                anchor_entry = {
                    **base_ref_entry,
                    "source_selector_seed": int(exp_sel_seed),
                    "source_selected_features_path": to_repo_relative_posix(sel_path, repo_root=root),
                    "source_selected_features_sha256": sel_sha,
                    "selected_indices": [int(i) for i in indices],
                    "original_retention": float(diag_ok["original_retention"]),
                    "noise_rejection": float(diag_ok["noise_rejection"]),
                    "expected_random_retention": float(diag_ok["expected_random_retention"]),
                    "expected_random_rejection": float(diag_ok["expected_random_rejection"]),
                }
                if model_id == "rf_filter":
                    source_ranking_id = f"srcrank_{compute_canonical_hash({'dataset': ds, 'seed': seed, 'run_id': rec['run_id'], 'ranking': sj['rf_ranking_indices'], 'importances': sj['rf_importances']}, length=12)}"
                    anchor_entry["source_ranking_id"] = source_ranking_id
                    anchor_entry["source_rf_fit_time"] = float(rec["selector_time"])
                    rf_anchors_map[cell_tag] = anchor_entry
                    rf_rankings_map[cell_tag] = {
                        "source_ranking_id": source_ranking_id,
                        "dataset": ds,
                        "repeat_seed": int(seed),
                        "d0": d0,
                        "dn": dn,
                        "source_run_id": str(rec["run_id"]),
                        "source_config_id": str(rec["config_id"]),
                        "source_commit": str(rec["git_commit"]),
                        "source_selector_seed": int(exp_sel_seed),
                        "source_rf_fit_time": float(rec["selector_time"]),
                        "source_selected_features_path": to_repo_relative_posix(sel_path, repo_root=root),
                        "source_selected_features_sha256": sel_sha,
                        "rf_ranking_indices": [int(i) for i in sj["rf_ranking_indices"]],
                        "rf_importances": [float(v) for v in sj["rf_importances"]],
                    }
                else:
                    rand_anchors_map[cell_tag] = anchor_entry

    n_expected = len(datasets) * len(seeds)
    all_ok = (
        len(issues) == 0
        and len(rf_rankings_map) == n_expected
        and len(rf_anchors_map) == n_expected
        and len(rand_anchors_map) == n_expected
        and len(full_mlp_refs_map) == n_expected
    )
    report: dict[str, Any] = {
        "audit_gate": "EV4.1",
        "study": "extended",
        "study_block": "e4",
        "status": "PASS" if all_ok else "FAIL",
        "bit_exact_training_reproducibility_claimed": False,
        "core_config_sha256": core_cfg_sha,
        "core_freeze_manifest_sha256": core_fm_sha,
        "core_git_commit": core_fm.get("git_commit") if core_fm else None,
        "core_config_id": core_fm.get("config_id") if core_fm else None,
        "verify_actual_dataset_snapshots": bool(verify_actual_dataset_snapshots),
        "verified_counts": {
            "rf_rankings": f"{len(rf_rankings_map)}/{n_expected}",
            "rf_50pct_anchors": f"{len(rf_anchors_map)}/{n_expected}",
            "random_50pct_anchors": f"{len(rand_anchors_map)}/{n_expected}",
            "full_mlp_n100_refs": f"{len(full_mlp_refs_map)}/{n_expected}",
        },
        "dataset_provenance": dataset_provenance,
        "rf_rankings": rf_rankings_map,
        "rf_50pct_anchors": rf_anchors_map,
        "random_50pct_anchors": rand_anchors_map,
        "full_mlp_n100_refs": full_mlp_refs_map,
        "issues": issues,
        "fallback_recommendation": None if all_ok else {
            "requires_human_approval": True,
            "affected_ranking_cells": sorted(f"{ds}_seed{s}" for ds, s in affected_cells),
            "max_extra_rf_refits": len(affected_cells),
            "affected_50pct_anchors": sorted(f"{ds}_seed{s}" for ds, s in affected_anchors),
            "max_extra_50pct_predictor_fits": 2 * len(affected_anchors),
        },
    }
    if output_audit_path is not None:
        write_json_atomic(output_audit_path, report)
    return report


def collect_block_e4_dependency_fingerprints(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    verify_actual_dataset_snapshots: bool = True,
) -> dict[str, Any]:
    """Collect verified E4 dependency fingerprints (EV4.1) and fail closed on any core source mismatch."""
    audit = audit_e4_core_sources(
        cfg=cfg,
        repo_root=repo_root,
        verify_actual_dataset_snapshots=verify_actual_dataset_snapshots,
    )
    if audit["status"] != "PASS":
        raise ValueError(f"EV4.1 source equivalence audit failed (fail-closed): {audit['issues'][:3]}")

    ds_prov = audit["dataset_provenance"]
    ranking_hashes = {k: v["source_selected_features_sha256"] for k, v in sorted(audit["rf_rankings"].items())}
    ranking_ids = {k: v["source_ranking_id"] for k, v in sorted(audit["rf_rankings"].items())}
    anchor_hashes = {
        "rf_filter": {
            k: {
                "run_id": v["source_run_id"],
                "csv": v["source_csv_sha256"],
                "meta": v["source_meta_sha256"],
                "sel": v["source_selected_features_sha256"],
            }
            for k, v in sorted(audit["rf_50pct_anchors"].items())
        },
        "random_selection": {
            k: {
                "run_id": v["source_run_id"],
                "csv": v["source_csv_sha256"],
                "meta": v["source_meta_sha256"],
                "sel": v["source_selected_features_sha256"],
            }
            for k, v in sorted(audit["random_50pct_anchors"].items())
        },
        "full_mlp": {
            k: {
                "run_id": v["source_run_id"],
                "csv": v["source_csv_sha256"],
                "meta": v["source_meta_sha256"],
            }
            for k, v in sorted(audit["full_mlp_n100_refs"].items())
        },
    }
    preflight_hashes = {ds: v["preflight_manifest_sha256"] for ds, v in ds_prov.items()}
    provenance_bundle = {
        "core_config_sha256": audit["core_config_sha256"],
        "core_freeze_manifest_sha256": audit["core_freeze_manifest_sha256"],
        "core_git_commit": audit["core_git_commit"],
        "dataset_provenance": ds_prov,
        "preflight_manifest_sha256": preflight_hashes,
        "ranking_ids": ranking_ids,
        "ranking_hashes": ranking_hashes,
        "anchor_hashes": anchor_hashes,
    }
    return {
        "core_config_sha256": audit["core_config_sha256"],
        "core_freeze_manifest_sha256": audit["core_freeze_manifest_sha256"],
        "core_config_id": audit["core_config_id"],
        "core_git_commit": audit["core_git_commit"],
        "dataset_snapshots": {ds: v["processed_snapshot_sha256"] for ds, v in ds_prov.items()},
        "raw_snapshots": {ds: v["raw_snapshot_sha256"] for ds, v in ds_prov.items()},
        "preflight_manifest_sha256": preflight_hashes,
        "split_ids": {ds: v["split_id"] for ds, v in ds_prov.items()},
        "split_manifest_sha256": {ds: v["split_manifest_sha256"] for ds, v in ds_prov.items()},
        "split_content_sha256": {ds: v["split_content_sha256"] for ds, v in ds_prov.items()},
        "subset_ids": {ds: v["subset_id"] for ds, v in ds_prov.items()},
        "split_counts": {ds: v["split_counts"] for ds, v in ds_prov.items()},
        "n_features": {ds: v["d0"] for ds, v in ds_prov.items()},
        "duplicate_policies": {ds: v["duplicate_policy"] for ds, v in ds_prov.items()},
        "selected_mlp_config_hashes": {ds: v["effective_mlp_config_hash"] for ds, v in ds_prov.items()},
        "source_rf_ranking_ids": ranking_ids,
        "source_rf_ranking_sha256": ranking_hashes,
        "source_anchor_hashes": anchor_hashes,
        "source_provenance_sha256": compute_canonical_hash(provenance_bundle, length=64),
    }


def slice_rf_ranking_for_budget(
    source_ranking_entry: dict[str, Any],
    k: int,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Slice top-k prefix from verified immutable Core RF ranking, then sort ascending in original feature order.

    Never uses noise masks or labels. Records separate actual RF fit time (0.0) vs slicing overhead.
    """
    t0 = time.perf_counter()
    d0 = int(source_ranking_entry["d0"])
    dn = int(source_ranking_entry["dn"])
    n_total = d0 + dn
    if not (1 <= int(k) <= n_total):
        raise ValueError(f"Requested k={k} out of bounds [1, {n_total}].")
    ranking = source_ranking_entry["rf_ranking_indices"]
    if len(ranking) != n_total or sorted(ranking) != list(range(n_total)):
        raise ValueError("Source rf_ranking_indices is not a valid full permutation.")
    if len(feature_names) != n_total:
        raise ValueError(f"feature_names length {len(feature_names)} != {n_total}.")

    prefix = [int(i) for i in ranking[: int(k)]]
    selected_sorted = sorted(prefix)
    elapsed = float(time.perf_counter() - t0)
    diag = compute_selection_diagnostics(selected_sorted, d0=d0, dn=dn)
    return {
        "selector": "rf_filter",
        "selected_indices": selected_sorted,
        "selected_feature_names": [str(feature_names[i]) for i in selected_sorted],
        "rf_prefix_unorderered": prefix,
        "rf_fit_reused": True,
        "actual_new_rf_fit_time": 0.0,
        "actual_selection_slicing_overhead": elapsed,
        "source_rf_fit_time": float(source_ranking_entry["source_rf_fit_time"]),
        "source_ranking_id": str(source_ranking_entry["source_ranking_id"]),
        "source_ranking_run_id": str(source_ranking_entry["source_run_id"]),
        "source_ranking_sha256": str(source_ranking_entry["source_selected_features_sha256"]),
        "source_ranking_path": str(source_ranking_entry["source_selected_features_path"]),
        "selector_seed": int(source_ranking_entry["source_selector_seed"]),
        "diagnostics": diag,
    }


def select_e4_random_for_budget(
    d0: int,
    dn: int,
    k: int,
    selector_seed: int,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Run Core uniform random selection without replacement under E2/N100 seed semantics (non-nested across k)."""
    n_total = int(d0) + int(dn)
    if len(feature_names) != n_total:
        raise ValueError(f"feature_names length {len(feature_names)} != {n_total}.")
    res = select_random_features(n_features=n_total, k=int(k), seed=int(selector_seed))
    selected_sorted = list(res.selected_indices)
    diag = compute_selection_diagnostics(selected_sorted, d0=int(d0), dn=int(dn))
    return {
        "selector": "random_selection",
        "selected_indices": selected_sorted,
        "selected_feature_names": [str(feature_names[i]) for i in selected_sorted],
        "rf_fit_reused": False,
        "random_subsets_nested": False,
        "actual_new_rf_fit_time": 0.0,
        "actual_selection_slicing_overhead": float(res.selector_time),
        "source_rf_fit_time": 0.0,
        "selector_seed": int(selector_seed),
        "diagnostics": diag,
    }


def validate_e4_selection_artifact_payload(
    sel_payload: Any,
    *,
    expected_run_id: str,
    expected_dataset: str,
    expected_budget_ratio: float,
    expected_selector: str,
    expected_selector_seed: int,
    expected_d0: int,
    expected_dn: int,
    expected_k: int,
    source_ranking_entry: dict[str, Any] | None = None,
) -> list[str]:
    """Validate E4 selected-feature JSON structure, general-k diagnostics, and source/random reproducibility."""
    errors: list[str] = []
    if not isinstance(sel_payload, dict):
        return ["Selection artifact root must be a JSON object."]

    for field, exp in (
        ("study", "extended"),
        ("study_block", "e4"),
        ("run_id", expected_run_id),
        ("dataset", expected_dataset),
        ("condition", "N100"),
        ("selector", expected_selector),
    ):
        if sel_payload.get(field) != exp:
            errors.append(f"{field}={sel_payload.get(field)!r} != {exp!r}")

    q_val = _to_float_or_none(sel_payload.get("budget_ratio"))
    if q_val is None or abs(q_val - float(expected_budget_ratio)) > 1e-9:
        errors.append(f"budget_ratio={sel_payload.get('budget_ratio')!r} != {expected_budget_ratio!r}")

    for field, exp in (
        ("selector_seed", expected_selector_seed),
        ("d0", expected_d0),
        ("dn", expected_dn),
        ("k", expected_k),
    ):
        raw_v = sel_payload.get(field)
        if not isinstance(raw_v, int) or isinstance(raw_v, bool) or raw_v != int(exp):
            errors.append(f"{field}={raw_v!r} != {exp!r}")

    n_total = int(expected_d0) + int(expected_dn)
    indices = sel_payload.get("selected_indices")
    if (
        not isinstance(indices, list)
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
        or len(indices) != int(expected_k)
        or len(set(indices)) != len(indices)
        or indices != sorted(indices)
        or (indices and (indices[0] < 0 or indices[-1] >= n_total))
    ):
        errors.append("Invalid selected_indices for E4.")
        return errors

    expected_diag = compute_selection_diagnostics(indices, d0=int(expected_d0), dn=int(expected_dn))
    stored_diag = sel_payload.get("diagnostics")
    if not isinstance(stored_diag, dict):
        errors.append("Missing or invalid diagnostics object.")
    else:
        for ik in ("selected_original_count", "selected_noise_count", "k"):
            if stored_diag.get(ik) != expected_diag[ik]:
                errors.append(f"diagnostics[{ik!r}]={stored_diag.get(ik)!r} != {expected_diag[ik]!r}")
        for fk in ("original_retention", "noise_rejection", "expected_random_retention", "expected_random_rejection"):
            ev = expected_diag[fk]
            sv = stored_diag.get(fk)
            if ev is None or not isinstance(sv, (int, float)) or isinstance(sv, bool) or not math.isfinite(float(sv)) or abs(float(sv) - float(ev)) > 1e-9:
                errors.append(f"diagnostics[{fk!r}]={sv!r} != {ev!r}")

    if expected_selector == "rf_filter":
        if sel_payload.get("rf_fit_reused") is not True:
            errors.append("rf_fit_reused must be True for reused E4 RF ranking.")
        src_path = sel_payload.get("source_ranking_path")
        if not _is_portable_rel_str(src_path):
            errors.append(f"Non-portable source_ranking_path: {src_path!r}")
        if source_ranking_entry is not None:
            if sel_payload.get("source_ranking_id") != source_ranking_entry["source_ranking_id"]:
                errors.append("source_ranking_id mismatch.")
            if sel_payload.get("source_ranking_sha256") != source_ranking_entry["source_selected_features_sha256"]:
                errors.append("source_ranking_sha256 mismatch.")
            expected_slice = sorted(source_ranking_entry["rf_ranking_indices"][: int(expected_k)])
            if indices != expected_slice:
                errors.append("E4 selected_indices does not equal sorted Top-k prefix of source Core RF ranking.")
    elif expected_selector == "random_selection":
        if sel_payload.get("rf_fit_reused") is not False:
            errors.append("rf_fit_reused must be False for random_selection.")
        if sel_payload.get("random_subsets_nested") is not False:
            errors.append("random_subsets_nested must be False.")
        regen = select_random_features(n_total, int(expected_k), int(expected_selector_seed))
        if list(regen.selected_indices) != indices:
            errors.append("E4 random selected_indices does not match Core uniform RNG draw.")
    return errors


def _load_e4_training_and_optional_holdout(
    dataset_name: str,
    cfg: dict[str, Any],
    *,
    include_holdout: bool,
    expected_deps: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load cached dataset, verify actual raw/processed SHA-256 and canonical core split, and preprocess on train ONLY."""
    root = (repo_root or Path.cwd()).resolve()
    ds_cfg = cfg["datasets"][dataset_name]
    openml_id = int(ds_cfg["openml_id"])
    cache_dir = _resolve_repo_rel_or_abs(root, str(cfg["paths"]["data_cache"]))
    core_manifests_dir = _resolve_repo_rel_or_abs(root, str(cfg["core_reference"]["core_manifests_dir"]))
    split_path = core_manifests_dir / f"split_{dataset_name}.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Core split manifest not found: {split_path}")
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    sp_check = verify_split_manifest_integrity(split_manifest, split_path=split_path)

    X_df, y_series, _ = fetch_openml_dataset(openml_id=openml_id, cache_dir=cache_dir)
    raw_sha = compute_dataframe_snapshot_sha256(X_df, y_series)
    dup_policy = str(ds_cfg["duplicate_policy"])
    sentinel_val = float(ds_cfg.get("sentinel_value", -999.0))
    X_proc, y_proc, dedup_info = apply_duplicate_policy(
        X_df, y_series, duplicate_policy=dup_policy, sentinel_value=sentinel_val
    )
    proc_sha = compute_dataframe_snapshot_sha256(X_proc, y_proc)

    if raw_sha != str(split_manifest.get("raw_snapshot_sha256")) or proc_sha != str(
        split_manifest.get("processed_snapshot_sha256", split_manifest.get("snapshot_sha256"))
    ):
        raise ValueError(f"Actual dataset snapshot hash mismatch against Core split manifest for {dataset_name!r}.")
    if expected_deps is not None:
        if raw_sha != expected_deps["raw_snapshots"][dataset_name] or proc_sha != expected_deps["dataset_snapshots"][dataset_name]:
            raise ValueError(f"Actual dataset snapshot hash mismatch vs E4 freeze dependencies for {dataset_name!r}.")
        if sp_check["split_id"] != expected_deps["split_ids"][dataset_name]:
            raise ValueError(f"Split ID mismatch vs E4 freeze dependencies for {dataset_name!r}.")
        if sp_check["split_manifest_sha256"] != expected_deps["split_manifest_sha256"][dataset_name]:
            raise ValueError(f"Split manifest SHA-256 mismatch vs E4 freeze dependencies for {dataset_name!r}.")
        if sp_check["split_content_sha256"] != expected_deps["split_content_sha256"][dataset_name]:
            raise ValueError(f"Split content SHA-256 mismatch vs E4 freeze dependencies for {dataset_name!r}.")
        if compute_subset_id(split_manifest["train_used_original_row_ids"]) != expected_deps["subset_ids"][dataset_name]:
            raise ValueError(f"Training subset_id mismatch vs E4 freeze dependencies for {dataset_name!r}.")

    train_bundle = build_training_bundle(
        dataset_name=dataset_name,
        openml_id=openml_id,
        X_df=X_proc,
        y_series=y_proc,
        split_manifest=split_manifest,
        cfg=cfg,
    )
    tx_bundle, preprocessor = preprocess_training_bundle(train_bundle, cfg)
    ctx: dict[str, Any] = {
        "tx_bundle": tx_bundle,
        "preprocessor": preprocessor,
        "subset_id": compute_subset_id(split_manifest["train_used_original_row_ids"]),
        "provenance": {
            "raw_snapshot_sha256": raw_sha,
            "processed_snapshot_sha256": proc_sha,
            "split_id": sp_check["split_id"],
            "n_rows_raw": dedup_info["n_rows_raw"],
            "n_rows_processed": dedup_info["n_rows_processed"],
        },
    }
    if include_holdout:
        holdout = build_holdout_bundle(
            dataset_name=dataset_name,
            openml_id=openml_id,
            X_df=X_proc,
            y_series=y_proc,
            split_manifest=split_manifest,
            cfg=cfg,
        )
        ctx["holdout"] = holdout
        ctx["X_test_tx"] = transform_features(preprocessor, holdout.X_test)
    return ctx


def build_proposed_freeze_e4_preview(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    verify_actual_dataset_snapshots: bool = True,
    out_path: str | Path | None = None,
) -> Path:
    """Write non-authoritative Freeze-E4 proposal preview JSON (fails live freeze guard until human freeze)."""
    output_root = _assert_block_e4(cfg)
    root = (repo_root or Path.cwd()).resolve()
    deps = collect_block_e4_dependency_fingerprints(
        cfg=cfg, repo_root=root, verify_actual_dataset_snapshots=verify_actual_dataset_snapshots
    )
    scope = build_block_e4_freeze_scope(cfg, d0_map=deps["n_features"])
    config_sha256 = compute_config_sha256(cfg)
    target = out_path or f"{cfg['paths']['manifests_dir']}/proposed_freeze_e4_preview.json"
    safe_out = resolve_safe_extension_path(target, output_root, repo_root=root)
    payload = {
        "manifest_kind": "extension_block_freeze_proposal",
        "proposal_only": True,
        "frozen": bool(cfg.get("frozen", False)),
        "study": "extended",
        "study_block": "e4",
        "proposed_config_id_when_frozen_false": f"extcfg_e4_{config_sha256[:12]}",
        "config_sha256": config_sha256,
        "approved_environments": list(cfg["execution"].get("approved_environments", [])) or ["env_f058bef6e78e"],
        "scope": scope,
        "dependency_fingerprints": deps,
        "core_expected_config_sha256": cfg["core_reference"]["expected_core_config_sha256"],
        "decisions_approval_ref": "PENDING",
        "approved_by_human": "PENDING",
        "note": "PROPOSAL ONLY (configs/extension_e4.yaml has frozen: false). Must NOT be used to authorize final E4 execution.",
    }
    write_json_atomic(safe_out, payload)
    return safe_out


def run_block_e4_smoke(
    cfg: dict[str, Any],
    dataset_name: str = "pol",
    repeat_seed: int = 42,
    device: str = "cpu",
    dataset_context_loader_fn: Callable[..., dict[str, Any]] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run validation-only E4 smoke test (seed 42, q in {0.25, 0.75}, 4 fresh MLP fits, 0 RF fits, zero test access)."""
    output_root = _assert_block_e4(cfg)
    root = (repo_root or Path.cwd()).resolve()
    if dataset_name not in cfg.get("datasets", {}):
        raise KeyError(f"Dataset {dataset_name!r} not in Block E4 config.")

    pilot_dir = resolve_safe_extension_path(cfg["paths"]["pilot_dir"], output_root, repo_root=root)
    sel_pilot_dir = resolve_safe_extension_path(
        Path(cfg["paths"]["selected_features_dir"]) / "pilot", output_root, repo_root=root
    )
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)
    resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache", repo_root=root)

    audit = audit_e4_core_sources(cfg=cfg, repo_root=root, verify_actual_dataset_snapshots=True)
    if audit["status"] != "PASS":
        raise ValueError(f"EV4.1 audit failed before smoke test: {audit['issues'][:3]}")

    ds_prov = audit["dataset_provenance"][dataset_name]
    cell_tag = f"{dataset_name}_seed{int(repeat_seed)}"
    rf_ranking = audit["rf_rankings"][cell_tag]
    rand_anchor = audit["random_50pct_anchors"][cell_tag]

    ctx = (
        dataset_context_loader_fn(dataset_name, cfg, include_holdout=False)
        if dataset_context_loader_fn is not None
        else _load_e4_training_and_optional_holdout(dataset_name, cfg, include_holdout=False, repo_root=root)
    )
    if "holdout" in ctx or "X_test_tx" in ctx:
        raise AssertionError("Validation-only E4 smoke test must never load holdout test data.")
    tx_bundle = ctx["tx_bundle"]

    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads, repo_root=root)
    write_environment_manifest(manifests_dir / f"{env_meta['environment_id']}.json", env_meta)

    scheme = str(cfg["seed_scheme_version"])
    cond = str(cfg["e4"]["condition"])
    sel_exp_sem = str(cfg["e4"].get("selector_seed_experiment_semantic", "E2"))
    n_seeds = derive_noise_seeds(dataset_name, int(repeat_seed), scheme_version=scheme)
    train_pool = generate_split_noise_pool(tx_bundle.X_train.shape[0], tx_bundle.d0, n_seeds["train"])
    val_pool = generate_split_noise_pool(tx_bundle.X_val.shape[0], tx_bundle.d0, n_seeds["val"])
    noisy = inject_training_bundle_noise(
        tx_bundle, cond, {"train": n_seeds["train"], "val": n_seeds["val"]}, train_pool=train_pool, val_pool=val_pool
    )
    # Match E2/N100 core 50% random anchor using same seed/dimension as sanity check.
    k_50 = compute_e4_k(noisy.d0, noisy.dn, float(cfg["e4"]["anchor_budget_ratio"]))
    rand_50_check = select_e4_random_for_budget(
        noisy.d0, noisy.dn, k_50, rand_anchor["source_selector_seed"], noisy.feature_names
    )
    if rand_50_check["selected_indices"] != rand_anchor["selected_indices"]:
        raise AssertionError("Smoke test 50% Random Selection failed exact Core anchor match.")

    mlp_train_cfg = cfg["models"]["mlp_training"]
    mlp_arch_cfg = cfg["models"]["selected"][dataset_name]["mlp"]
    labels = tuple(int(x) for x in cfg["evaluation"]["labels"])
    zero_div = float(cfg["evaluation"]["macro_f1_zero_division"])
    threshold = float(mlp_train_cfg["threshold"])
    config_id = f"extcfg_e4_{compute_config_sha256(cfg)[:12]}"

    new_ratios = [float(r) for r in cfg["e4"]["budget_ratios"] if abs(float(r) - float(cfg["e4"]["anchor_budget_ratio"])) > 1e-9]
    smoke_rows: list[dict[str, Any]] = []
    for q in new_ratios:
        q_tag = format_budget_tag(q)
        k = compute_e4_k(noisy.d0, noisy.dn, q)
        for model_id in cfg["e4"]["models"]:
            sel_seed = derive_selector_seed(dataset_name, int(repeat_seed), sel_exp_sem, cond, str(model_id), scheme_version=scheme)
            if model_id == "rf_filter":
                sel_info = slice_rf_ranking_for_budget(rf_ranking, k=k, feature_names=noisy.feature_names)
            else:
                sel_info = select_e4_random_for_budget(noisy.d0, noisy.dn, k, sel_seed, noisy.feature_names)

            run_id = f"extE4_{dataset_name}_E4_{model_id}_{cond}_{q_tag}_seed{int(repeat_seed)}_smoke"
            sel_path = sel_pilot_dir / f"{run_id}.json"
            sel_payload = {
                "study": "extended",
                "study_block": "e4",
                "phase": "pilot_validation_only",
                "is_final_result": False,
                "smoke_not_final": True,
                "run_id": run_id,
                "dataset": dataset_name,
                "condition": cond,
                "budget_ratio": float(q),
                "budget_tag": q_tag,
                "d0": noisy.d0,
                "dn": noisy.dn,
                "k": k,
                **sel_info,
            }
            write_selected_features_atomic(sel_path, sel_payload)

            X_tr_sel = apply_selected_features(noisy.X_train, sel_info["selected_indices"])
            X_va_sel = apply_selected_features(noisy.X_val, sel_info["selected_indices"])
            model_seed = derive_model_seed(dataset_name, int(repeat_seed), str(model_id), scheme_version=scheme)
            fit_res = train_mlp(
                X_train=X_tr_sel,
                y_train=noisy.y_train,
                X_val=X_va_sel,
                y_val=noisy.y_val,
                mlp_arch_cfg=mlp_arch_cfg,
                mlp_train_cfg=mlp_train_cfg,
                model_seed=model_seed,
                device=device,
                cpu_threads=cpu_threads,
                labels=labels,
                zero_division=zero_div,
                model_id=str(model_id),
            )
            diag = sel_info["diagnostics"]
            sel_oh = float(sel_info["actual_selection_slicing_overhead"])
            total_actual = sel_oh + float(fit_res.train_time)
            row = {
                "run_id": run_id,
                "experiment": "E4",
                "dataset": dataset_name,
                "openml_id": ds_prov["openml_id"],
                "model": str(model_id),
                "condition": cond,
                "noise_ratio": float(cfg["noise"]["levels"][cond]),
                "n_original_features": noisy.d0,
                "n_noise_features": noisy.dn,
                "n_selected_features": k,
                "n_train": tx_bundle.n_train_used,
                "repeat_seed": int(repeat_seed),
                "split_seed": int(cfg["split"]["split_seed"]),
                "subsample_seed": int(cfg["split"]["subsample_seed"]),
                "noise_seed": int(n_seeds["train"]),
                "model_seed": int(model_seed),
                "selector_seed": int(sel_info["selector_seed"]),
                "split_id": tx_bundle.split_id,
                "val_accuracy": float(fit_res.val_accuracy),
                "val_macro_f1": float(fit_res.val_macro_f1),
                "test_accuracy": None,
                "test_macro_f1": None,
                "test_roc_auc": None,
                "selector_time": sel_oh,
                "train_time": float(fit_res.train_time),
                "total_fit_time": total_actual,
                "epochs_run": int(fit_res.epochs_run or 0),
                "best_epoch": int(fit_res.best_epoch or 0),
                "n_params": int(fit_res.n_params or 0),
                "selected_original_count": int(diag["selected_original_count"]),
                "selected_noise_count": int(diag["selected_noise_count"]),
                "config_id": config_id,
                "git_commit": str(env_meta["git_commit"]),
                "environment_id": str(env_meta["environment_id"]),
                "device": device,
                "status": "success",
                "notes": f"SMOKE_VALIDATION_ONLY_NOT_FINAL|budget_ratio={q}|source_ranking_id={sel_info.get('source_ranking_id','NA')}",
            }
            sidecar = {
                "study": "extended",
                "study_block": "e4",
                "phase": "pilot_validation_only",
                "is_final_result": False,
                "smoke_not_final": True,
                "status": "success",
                "budget_ratio": float(q),
                "budget_tag": q_tag,
                "subset_id": ctx["subset_id"],
                "input_dim": k,
                "n_params": int(fit_res.n_params or 0),
                "noise_fingerprint": {"train": noisy.noise_fingerprint_train, "val": noisy.noise_fingerprint_val, "test": None},
                "seed_stream_manifest": {"noise": {"train": int(n_seeds["train"]), "val": int(n_seeds["val"]), "test": None}, "model_seed": int(model_seed), "selector_seed": int(sel_info["selector_seed"])},
                "selected_features_path": to_repo_relative_posix(sel_path, repo_root=root),
                "rf_fit_reused": bool(sel_info["rf_fit_reused"]),
                "source_ranking_id": sel_info.get("source_ranking_id"),
                "source_ranking_sha256": sel_info.get("source_ranking_sha256"),
                "timing_breakdown": {
                    "actual_new_rf_fit_time": 0.0,
                    "actual_selection_slicing_overhead": sel_oh,
                    "historical_source_rf_fit_time": float(sel_info["source_rf_fit_time"]),
                    "estimated_standalone_end_to_end_time": float(sel_info["source_rf_fit_time"]) + sel_oh + float(fit_res.train_time),
                },
                "val_roc_auc": fit_res.val_roc_auc,
                "val_loss": float(fit_res.val_loss),
                "diagnostics": diag,
            }
            write_run_record_atomic(pilot_dir / f"{run_id}.csv", pilot_dir / f"{run_id}.meta.json", row, sidecar, phase="pilot_validation_only")
            smoke_rows.append({
                "run_id": run_id,
                "dataset": dataset_name,
                "repeat_seed": int(repeat_seed),
                "budget_ratio": float(q),
                "budget_tag": q_tag,
                "k": k,
                "model": str(model_id),
                "input_dim": k,
                "n_params": int(fit_res.n_params or 0),
                "val_accuracy": float(fit_res.val_accuracy),
                "val_macro_f1": float(fit_res.val_macro_f1),
                "test_accuracy": "NA",
                "original_retention": float(diag["original_retention"]),
                "noise_rejection": float(diag["noise_rejection"]),
                "rf_fit_reused": bool(sel_info["rf_fit_reused"]),
                "source_ranking_id": sel_info.get("source_ranking_id"),
            })

    summary = {
        "study": "extended",
        "study_block": "e4",
        "phase": "pilot_validation_only",
        "is_final_result": False,
        "smoke_not_final": True,
        "dataset": dataset_name,
        "repeat_seed": int(repeat_seed),
        "environment_id": str(env_meta["environment_id"]),
        "new_validation_only_fits": len(smoke_rows),
        "new_rf_fits": 0,
        "test_noise_generated": False,
        "test_evaluation_called": False,
        "random_50pct_anchor_verified": True,
        "rows": smoke_rows,
    }
    write_json_atomic(pilot_dir / "smoke_e4_summary.json", summary)
    write_csv_atomic(
        pilot_dir / "smoke_e4_summary.csv",
        list(smoke_rows[0].keys()),
        smoke_rows,
    )
    return summary


def _validate_e4_final_record(
    csv_path: Path,
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    audit: dict[str, Any],
    *,
    output_root: str,
    expected_new_set: set[tuple[str, float, str, int]],
    repo_root: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None, str | None, tuple[str, float, str, int] | None]:
    """Validate one E4 final CSV/sidecar/selection trio strictly (shared by E4-F2 analyzer and E4-F3 resume).

    Returns (validated_record, issue_type, issue_detail, failed_cell_tuple_if_failed).
    """
    meta_path = csv_path.with_name(csv_path.stem + ".meta.json")
    if not meta_path.exists():
        return None, "missing_sidecar", "Missing .meta.json", None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, "corrupt_sidecar", str(exc), None
    if not isinstance(meta, dict):
        return None, "corrupt_sidecar", "Sidecar is not a JSON object", None

    if meta.get("study") != "extended" or meta.get("study_block") != "e4" or meta.get("phase") != "final":
        return None, "wrong_study_block_or_phase", f"{meta.get('study')}/{meta.get('study_block')}/{meta.get('phase')}", None

    rec, row_err = _read_single_csv_row(csv_path)
    if row_err or rec is None:
        return None, "invalid_csv", row_err or "CSV read failed", None
    if rec.get("run_id") != csv_path.stem:
        return None, "run_id_filename_mismatch", f"{rec.get('run_id')!r} != {csv_path.stem!r}", None

    ds = rec["dataset"]
    model_id = rec["model"]
    rep_seed = _to_int_or_none(rec.get("repeat_seed"))
    q_val = _to_float_or_none(meta.get("budget_ratio"))

    scope = manifest.get("scope", {})
    deps = manifest.get("dependency_fingerprints", {})
    new_ratios = [float(r) for r in scope.get("new_budget_ratios", [])]
    q_norm = next((r for r in new_ratios if q_val is not None and abs(float(r) - q_val) <= 1e-9), None)

    if rec.get("status") != "success" or meta.get("status") != "success":
        failed_ct = (ds, float(q_norm), model_id, rep_seed) if (q_norm is not None and rep_seed is not None) else None
        return None, "failed_or_incomplete_excluded", f"csv_status={rec.get('status')!r}, meta_status={meta.get('status')!r}", failed_ct

    cond = str(cfg["e4"]["condition"])
    if rec["experiment"] != "E4" or rec["condition"] != cond:
        return None, "invalid_experiment_or_condition", f"{rec['experiment']}/{rec['condition']}", None

    if q_norm is None or rep_seed is None or (ds, float(q_norm), model_id, rep_seed) not in expected_new_set:
        return None, "unexpected_experimental_cell", f"{ds}/{q_val}/{model_id}/seed{rep_seed}", None

    d0 = int(deps["n_features"][ds])
    dn = compute_dn(d0, cond)
    k_exp = compute_e4_k(d0, dn, q_norm)
    q_tag = format_budget_tag(q_norm)
    scheme = str(cfg["seed_scheme_version"])
    sel_exp_sem = str(cfg["e4"].get("selector_seed_experiment_semantic", "E2"))
    expected_cpu_threads = int(cfg["execution"]["cpu_threads"])
    approved_envs = set(manifest.get("approved_environments", []))
    subset_id = str(deps["subset_ids"][ds])
    split_id_exp = str(deps["split_ids"][ds])
    ds_snap_exp = str(deps["dataset_snapshots"][ds])
    raw_snap_exp = str(deps["raw_snapshots"][ds])
    n_train_exp = int(deps["split_counts"][ds]["n_train_used"])
    mlp_arch = cfg["models"]["selected"][ds]["mlp"]
    cand_exp = str(mlp_arch["candidate_id"])
    eff_hash_exp = str(deps["selected_mlp_config_hashes"][ds])
    exp_n_params = expected_mlp_n_params(k_exp, mlp_arch["hidden_dims"])
    exp_model_seed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
    exp_sel_seed = derive_selector_seed(ds, rep_seed, sel_exp_sem, cond, model_id, scheme_version=scheme)
    exp_nseeds = derive_noise_seeds(ds, rep_seed, scheme_version=scheme)
    core_fp = audit["full_mlp_n100_refs"][f"{ds}_seed{rep_seed}"]["source_noise_fingerprint"]
    cell_tag = f"{ds}_seed{rep_seed}"

    cell_key = compute_ext_scientific_cell_key(
        study_block="e4",
        dataset=ds,
        dataset_snapshot_id=ds_snap_exp,
        parent_split_id=split_id_exp,
        subset_id=subset_id,
        n_train=n_train_exp,
        experiment="E4",
        condition=cond,
        actual_dn=dn,
        model=model_id,
        selector=model_id,
        k_effective=k_exp,
        repeat_seed=rep_seed,
        config_id=str(manifest["config_id"]),
        noise_scheme_version=scheme,
    )
    exec_key = compute_ext_execution_key(
        identity_key=cell_key,
        study_block="e4",
        phase="final",
        git_commit=str(manifest["git_commit"]),
        environment_id=rec["environment_id"],
        device=rec["device"],
        cpu_threads=expected_cpu_threads,
    )

    noise_ratio_val = _to_float_or_none(rec.get("noise_ratio"))
    actual_noise_ratio_val = _to_float_or_none(meta.get("actual_noise_ratio"))
    if (
        _to_int_or_none(rec["openml_id"]) != int(cfg["datasets"][ds]["openml_id"])
        or rec["split_id"] != split_id_exp
        or meta.get("parent_split_id") != split_id_exp
        or meta.get("subset_id") != subset_id
        or meta.get("dataset_snapshot_id") != ds_snap_exp
        or meta.get("raw_snapshot_id") != raw_snap_exp
        or _to_int_or_none(rec["n_train"]) != n_train_exp
        or _to_int_or_none(rec["n_original_features"]) != d0
        or _to_int_or_none(rec["n_noise_features"]) != dn
        or _to_int_or_none(rec["n_selected_features"]) != k_exp
        or _to_int_or_none(meta.get("input_dim")) != k_exp
        or _to_int_or_none(rec["n_params"]) != exp_n_params
        or _to_int_or_none(meta.get("n_params")) != exp_n_params
        or meta.get("budget_tag") != q_tag
        or noise_ratio_val is None
        or abs(noise_ratio_val - float(cfg["noise"]["levels"][cond])) > 1e-9
        or actual_noise_ratio_val is None
        or abs(actual_noise_ratio_val - compute_actual_noise_ratio(d0, dn)) > 1e-9
    ):
        return None, "dimension_split_or_snapshot_mismatch", f"{ds}/{q_tag}/seed{rep_seed}", None

    if (
        rec["config_id"] != manifest["config_id"]
        or meta.get("freeze_manifest_config_id") != manifest["config_id"]
        or meta.get("freeze_manifest_config_sha256") != manifest["config_sha256"]
        or rec["git_commit"] != manifest["git_commit"]
        or meta.get("freeze_manifest_git_commit") != manifest["git_commit"]
        or rec["environment_id"] not in approved_envs
        or _to_int_or_none(meta.get("cpu_threads")) != expected_cpu_threads
        or meta.get("candidate_id") != cand_exp
        or meta.get("effective_model_config_hash") != eff_hash_exp
        or meta.get("scientific_cell_key") != cell_key
        or meta.get("execution_key") != exec_key
        or _to_int_or_none(rec["model_seed"]) != exp_model_seed
        or _to_int_or_none(rec["selector_seed"]) != exp_sel_seed
        or _to_int_or_none(rec["noise_seed"]) != int(exp_nseeds["train"])
        or _to_int_or_none(rec["split_seed"]) != int(cfg["split"]["split_seed"])
        or _to_int_or_none(rec["subsample_seed"]) != int(cfg["split"]["subsample_seed"])
    ):
        return None, "provenance_or_identity_mismatch", f"cell={cell_key}", None

    exp_seed_manifest = {
        "noise": {k: int(v) for k, v in exp_nseeds.items()},
        "model_seed": int(exp_model_seed),
        "selector_seed": int(exp_sel_seed),
    }
    if meta.get("seed_stream_manifest") != exp_seed_manifest or meta.get("noise_fingerprint") != core_fp:
        return None, "noise_or_seed_stream_mismatch", f"{ds}/seed{rep_seed}", None

    metrics_vals: dict[str, float | None] = {}
    for m_col in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1"):
        mv = _to_float_or_none(rec.get(m_col))
        if mv is None or not (0.0 <= mv <= 1.0):
            return None, "invalid_metrics", f"{m_col}={rec.get(m_col)!r}", None
        metrics_vals[m_col] = mv
    for opt_src, opt_key, val_raw in (
        ("csv", "test_roc_auc", rec.get("test_roc_auc")),
        ("meta", "val_roc_auc", meta.get("val_roc_auc")),
    ):
        if val_raw not in (None, "", "NA"):
            ov = _to_float_or_none(val_raw)
            if ov is None or not (0.0 <= ov <= 1.0):
                return None, "invalid_optional_roc_auc", f"{opt_src}:{opt_key}={val_raw!r}", None
            if opt_key == "test_roc_auc":
                metrics_vals["test_roc_auc"] = ov
        elif opt_key == "test_roc_auc":
            metrics_vals["test_roc_auc"] = None

    val_loss = _to_float_or_none(meta.get("val_loss"))
    if val_loss is None or val_loss < 0.0:
        return None, "invalid_val_loss", f"val_loss={meta.get('val_loss')!r}", None

    sel_t = _to_float_or_none(rec.get("selector_time"))
    trn_t = _to_float_or_none(rec.get("train_time"))
    tot_t = _to_float_or_none(rec.get("total_fit_time"))
    tb = meta.get("timing_breakdown")
    if (
        sel_t is None or sel_t < 0.0
        or trn_t is None or trn_t < 0.0
        or tot_t is None or tot_t < 0.0
        or abs(tot_t - (sel_t + trn_t)) > 1e-6
        or not isinstance(tb, dict)
    ):
        return None, "invalid_runtime_fields", f"sel={sel_t}, trn={trn_t}, tot={tot_t}", None

    tb_rf_new = _to_float_or_none(tb.get("actual_new_rf_fit_time"))
    tb_oh = _to_float_or_none(tb.get("actual_selection_slicing_overhead"))
    tb_src_rf = _to_float_or_none(tb.get("historical_source_rf_fit_time"))
    tb_e2e = _to_float_or_none(tb.get("estimated_standalone_end_to_end_time"))
    if (
        tb_rf_new is None or abs(tb_rf_new - 0.0) > 1e-12
        or tb_oh is None or tb_oh < 0.0
        or tb_src_rf is None or tb_src_rf < 0.0
        or tb_e2e is None or tb_e2e < 0.0
        or abs(tb_oh - sel_t) > 1e-6
    ):
        return None, "invalid_timing_breakdown", str(tb), None

    sel_rel = meta.get("selected_features_path")
    if not _is_portable_rel_str(sel_rel):
        return None, "non_portable_selection_path", str(sel_rel), None
    try:
        sel_abs = resolve_safe_extension_path(str(sel_rel), output_root, repo_root=repo_root)
    except ValueError as exc:
        return None, "unsafe_selection_path", str(exc), None
    if not sel_abs.exists():
        return None, "missing_selection_json", str(sel_rel), None
    try:
        sel_payload = json.loads(sel_abs.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, "corrupt_selection_json", str(exc), None

    src_rk = audit["rf_rankings"][cell_tag] if model_id == "rf_filter" else None
    sel_errs = validate_e4_selection_artifact_payload(
        sel_payload,
        expected_run_id=rec["run_id"],
        expected_dataset=ds,
        expected_budget_ratio=float(q_norm),
        expected_selector=model_id,
        expected_selector_seed=exp_sel_seed,
        expected_d0=d0,
        expected_dn=dn,
        expected_k=k_exp,
        source_ranking_entry=src_rk,
    )
    if sel_errs:
        return None, "invalid_selection_json", "; ".join(sel_errs), None

    diag = sel_payload["diagnostics"]
    if (
        _to_int_or_none(rec["selected_original_count"]) != int(diag["selected_original_count"])
        or _to_int_or_none(rec["selected_noise_count"]) != int(diag["selected_noise_count"])
        or meta.get("diagnostics") != diag
    ):
        return None, "selection_diagnostics_mismatch", "CSV/meta/selection JSON diagnostics mismatch", None

    if model_id == "rf_filter":
        assert src_rk is not None
        if (
            meta.get("rf_fit_reused") is not True
            or meta.get("source_ranking_id") != src_rk["source_ranking_id"]
            or meta.get("source_ranking_sha256") != src_rk["source_selected_features_sha256"]
        ):
            return None, "source_ranking_provenance_mismatch", f"{meta.get('source_ranking_id')}", None
    else:
        if meta.get("rf_fit_reused") is not False:
            return None, "rf_fit_reused_flag_invalid", f"{meta.get('rf_fit_reused')!r}", None

    validated = {
        "csv_row": rec,
        "cell_tuple": (ds, float(q_norm), model_id, rep_seed),
        "run_id": rec["run_id"],
        "is_source_reference": False,
        "source_study": "extended_e4",
        "source_run_id": rec["run_id"],
        "source_config_id": rec["config_id"],
        "source_commit": rec["git_commit"],
        "source_scientific_cell_key": cell_key,
        "source_execution_key": exec_key,
        "source_artifact_sha256": _sha256_file(csv_path),
        "source_ranking_id": sel_payload.get("source_ranking_id", "NA"),
        "equivalence_status": "NEW_FINAL_FIT",
        "dataset": ds,
        "openml_id": int(rec["openml_id"]),
        "budget_ratio": float(q_norm),
        "budget_tag": q_tag,
        "model": model_id,
        "condition": cond,
        "d0": d0,
        "dn": dn,
        "k": k_exp,
        "input_dim": k_exp,
        "n_params": exp_n_params,
        "n_train": n_train_exp,
        "repeat_seed": rep_seed,
        "split_id": rec["split_id"],
        "subset_id": subset_id,
        "environment_id": rec["environment_id"],
        "val_accuracy": float(metrics_vals["val_accuracy"]),
        "val_macro_f1": float(metrics_vals["val_macro_f1"]),
        "test_accuracy": float(metrics_vals["test_accuracy"]),
        "test_macro_f1": float(metrics_vals["test_macro_f1"]),
        "test_roc_auc": metrics_vals["test_roc_auc"],
        "actual_new_rf_fit_time": 0.0,
        "actual_new_selection_slicing_overhead": tb_oh,
        "actual_new_predictor_train_time": trn_t,
        "historical_source_rf_fit_time": tb_src_rf,
        "historical_source_selector_time": 0.0,
        "historical_source_train_time": 0.0,
        "estimated_standalone_per_config_pipeline_time": tb_e2e,
        "rf_fit_reused": bool(meta.get("rf_fit_reused")),
        "random_subsets_nested": sel_payload.get("random_subsets_nested", "NA"),
        "noise_fingerprint": meta["noise_fingerprint"],
        "selected_original_count": int(diag["selected_original_count"]),
        "selected_noise_count": int(diag["selected_noise_count"]),
        "original_retention": float(diag["original_retention"]),
        "noise_rejection": float(diag["noise_rejection"]),
        "expected_random_retention": float(diag["expected_random_retention"]),
        "expected_random_rejection": float(diag["expected_random_rejection"]),
    }
    return validated, None, None, None


def find_valid_block_e4_completed_execution(
    raw_dir: Path,
    output_root: str,
    *,
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    audit: dict[str, Any],
    execution_key: str,
    scientific_cell_key: str,
    target_cell: tuple[str, float, str, int],
    repo_root: Path | None = None,
) -> Path | None:
    """Strict extension-only resume locator for Block E4 final runs synchronized with analyzer validator (E4-F3)."""
    if not raw_dir.exists():
        return None
    target_set = {target_cell}
    for csv_path in sorted(raw_dir.glob("*.csv")):
        validated, issue_type, _, _ = _validate_e4_final_record(
            csv_path=csv_path,
            cfg=cfg,
            manifest=manifest,
            audit=audit,
            output_root=output_root,
            expected_new_set=target_set,
            repo_root=repo_root,
        )
        if issue_type is not None or validated is None:
            continue
        if (
            validated["source_execution_key"] == execution_key
            and validated["source_scientific_cell_key"] == scientific_cell_key
        ):
            return csv_path
    return None


def run_block_e4_final(
    cfg: dict[str, Any],
    freeze_manifest_path: Path,
    device: str,
    dataset: str | None = None,
    seed: int | None = None,
    seeds: list[int] | None = None,
    run_all: bool = False,
    resume: bool = False,
    validation_mode: str = "live",
    batch_id: str | None = None,
    batch_auth_ref: str | None = None,
    dataset_context_loader_fn: Callable[..., dict[str, Any]] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute authorized Block E4 final batch (25% & 75% budgets) under fail-closed live freeze & EV4.1 guards."""
    t0 = time.perf_counter()
    output_root = _assert_block_e4(cfg)
    if validation_mode != "live":
        raise ValueError("Historical manifest verification cannot authorize E4 final execution; mode='live' mandatory.")
    if seed is not None and seeds is not None:
        raise ValueError("Specify either 'seed' or 'seeds', not both.")
    if not run_all and dataset is None and seed is None and seeds is None:
        raise ValueError("--final requires --all, --seed/--seeds, or --dataset with --seed/--seeds.")

    root = (repo_root or Path.cwd()).resolve()
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)
    raw_dir = resolve_safe_extension_path(cfg["paths"]["raw_dir"], output_root, repo_root=root)
    sel_dir = resolve_safe_extension_path(Path(cfg["paths"]["selected_features_dir"]) / "final", output_root, repo_root=root)
    logs_dir = resolve_safe_extension_path(cfg["paths"]["logs_dir"], output_root, repo_root=root)
    resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache", repo_root=root)

    if not freeze_manifest_path.exists():
        raise FileNotFoundError(f"E4 freeze manifest not found: {freeze_manifest_path}")
    raw_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    if raw_manifest.get("manifest_kind") != "extension_block_freeze":
        raise ValueError(f"Refusing non-freeze manifest (manifest_kind={raw_manifest.get('manifest_kind')!r}).")

    manifest_scope = raw_manifest.get("scope", {})
    req_datasets = [str(dataset)] if dataset is not None else [str(d) for d in manifest_scope.get("datasets", [])]
    req_seeds = [int(seed)] if seed is not None else ([int(s) for s in seeds] if seeds is not None else [int(s) for s in manifest_scope.get("repeat_seeds", [])])

    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads, repo_root=root)
    audit = audit_e4_core_sources(cfg=cfg, repo_root=root, verify_actual_dataset_snapshots=True)
    if audit["status"] != "PASS":
        raise ValueError(f"EV4.1 audit failed before live E4 final execution: {audit['issues'][:3]}")
    expected_deps = collect_block_e4_dependency_fingerprints(cfg=cfg, repo_root=root, verify_actual_dataset_snapshots=True)
    new_ratios = [float(r) for r in cfg["e4"]["budget_ratios"] if abs(float(r) - float(cfg["e4"]["anchor_budget_ratio"])) > 1e-9]

    manifest = validate_extension_freeze_manifest(
        manifest_path=freeze_manifest_path,
        cfg=cfg,
        requested_block="e4",
        requested_scope={
            "datasets": req_datasets,
            "condition": str(cfg["e4"]["condition"]),
            "budget_ratios": [float(r) for r in cfg["e4"]["budget_ratios"]],
            "new_budget_ratios": new_ratios,
            "models": list(cfg["e4"]["models"]),
            "repeat_seeds": req_seeds,
        },
        env_meta=env_meta,
        mode="live",
        expected_dependency_fingerprints=expected_deps,
        repo_root=root,
    )
    write_environment_manifest(manifests_dir / f"{env_meta['environment_id']}.json", env_meta)

    manifest_deps = manifest["dependency_fingerprints"]
    config_id = str(manifest["config_id"])
    scheme = str(cfg["seed_scheme_version"])
    cond = str(cfg["e4"]["condition"])
    sel_exp_sem = str(cfg["e4"].get("selector_seed_experiment_semantic", "E2"))
    mlp_train_cfg = cfg["models"]["mlp_training"]
    labels = tuple(int(x) for x in cfg["evaluation"]["labels"])
    zero_div = float(cfg["evaluation"]["macro_f1_zero_division"])
    threshold = float(mlp_train_cfg["threshold"])

    cells = enumerate_e4_new_cells(cfg, d0_map=manifest_deps["n_features"], datasets=req_datasets, seeds=req_seeds)
    ds_contexts: dict[str, dict[str, Any]] = {}
    pool_cache: dict[tuple[str, int], dict[str, Any]] = {}
    loader = dataset_context_loader_fn or (
        lambda ds_name, c: _load_e4_training_and_optional_holdout(
            ds_name, c, include_holdout=True, expected_deps=manifest_deps, repo_root=root
        )
    )

    results: list[dict[str, Any]] = []
    successful_new_runs = 0
    valid_resumed_runs = 0
    failed_cells: list[dict[str, Any]] = []

    for cell in cells:
        ds = str(cell["dataset"])
        rep_seed = int(cell["repeat_seed"])
        q = float(cell["budget_ratio"])
        q_tag = str(cell["budget_tag"])
        k = int(cell["k"])
        model_id = str(cell["model"])
        cell_tag = f"{ds}_seed{rep_seed}"

        if ds not in ds_contexts:
            ds_contexts[ds] = loader(ds, cfg)
        ctx = ds_contexts[ds]
        tx_bundle = ctx["tx_bundle"]
        subset_id = str(ctx["subset_id"])
        ds_snapshot = str(manifest_deps["dataset_snapshots"][ds])

        if (ds, rep_seed) not in pool_cache:
            n_seeds = derive_noise_seeds(ds, rep_seed, scheme_version=scheme)
            pool_cache[(ds, rep_seed)] = {
                "seeds": n_seeds,
                "train": generate_split_noise_pool(tx_bundle.X_train.shape[0], tx_bundle.d0, n_seeds["train"]),
                "val": generate_split_noise_pool(tx_bundle.X_val.shape[0], tx_bundle.d0, n_seeds["val"]),
                "test": generate_split_noise_pool(ctx["X_test_tx"].shape[0], tx_bundle.d0, n_seeds["test"]),
            }
        pools = pool_cache[(ds, rep_seed)]
        n_seeds = pools["seeds"]
        dn_expected = int(cell["dn"])

        # Precompute exact expected noise fingerprints before running predictor.
        noisy_train_val = inject_training_bundle_noise(
            tx_bundle, cond, {"train": n_seeds["train"], "val": n_seeds["val"]}, train_pool=pools["train"], val_pool=pools["val"]
        )
        X_test_noisy, dn_test, fp_test = inject_noise_split(
            ctx["X_test_tx"], d0=tx_bundle.d0, condition=cond, noise_seed=n_seeds["test"], noise_pool=pools["test"]
        )
        assert dn_test == dn_expected == noisy_train_val.dn
        expected_fps = {"train": noisy_train_val.noise_fingerprint_train, "val": noisy_train_val.noise_fingerprint_val, "test": fp_test}

        cell_key = compute_ext_scientific_cell_key(
            study_block="e4",
            dataset=ds,
            dataset_snapshot_id=ds_snapshot,
            parent_split_id=tx_bundle.split_id,
            subset_id=subset_id,
            n_train=tx_bundle.n_train_used,
            experiment="E4",
            condition=cond,
            actual_dn=dn_expected,
            model=model_id,
            selector=model_id,
            k_effective=k,
            repeat_seed=rep_seed,
            config_id=config_id,
            noise_scheme_version=scheme,
        )
        exec_key = compute_ext_execution_key(
            identity_key=cell_key,
            study_block="e4",
            phase="final",
            git_commit=str(env_meta["git_commit"]),
            environment_id=str(env_meta["environment_id"]),
            device=device,
            cpu_threads=cpu_threads,
        )
        mlp_arch = cfg["models"]["selected"][ds]["mlp"]
        cand_id = str(mlp_arch["candidate_id"])
        eff_hash = str(manifest_deps["selected_mlp_config_hashes"][ds])
        model_seed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
        sel_seed = derive_selector_seed(ds, rep_seed, sel_exp_sem, cond, model_id, scheme_version=scheme)
        src_ranking_entry = audit["rf_rankings"][cell_tag] if model_id == "rf_filter" else None

        if resume:
            done_csv = find_valid_block_e4_completed_execution(
                raw_dir,
                output_root,
                cfg=cfg,
                manifest=manifest,
                audit=audit,
                execution_key=exec_key,
                scientific_cell_key=cell_key,
                target_cell=(ds, float(q), model_id, rep_seed),
                repo_root=root,
            )
            if done_csv is not None:
                done_row, _ = _read_single_csv_row(done_csv)
                valid_resumed_runs += 1
                results.append(dict(done_row or {}))
                continue

        stem_prefix = f"extE4_{ds}_E4_{model_id}_{cond}_{q_tag}_seed{rep_seed}__{exec_key}"
        attempt_id = next_attempt_id(raw_dir, stem_prefix)
        run_id = f"{stem_prefix}__a{attempt_id:02d}"
        csv_path = raw_dir / f"{run_id}.csv"
        meta_path = raw_dir / f"{run_id}.meta.json"
        err_path = raw_dir / f"{run_id}.error.txt"
        sel_path = sel_dir / f"{run_id}.json"
        sel_rel = to_repo_relative_posix(sel_path, repo_root=root)

        base_row = {
            "run_id": run_id,
            "experiment": "E4",
            "dataset": ds,
            "openml_id": int(cfg["datasets"][ds]["openml_id"]),
            "model": model_id,
            "condition": cond,
            "noise_ratio": float(cfg["noise"]["levels"][cond]),
            "n_original_features": tx_bundle.d0,
            "n_noise_features": dn_expected,
            "n_selected_features": k,
            "n_train": tx_bundle.n_train_used,
            "repeat_seed": rep_seed,
            "split_seed": int(cfg["split"]["split_seed"]),
            "subsample_seed": int(cfg["split"]["subsample_seed"]),
            "noise_seed": int(n_seeds["train"]),
            "model_seed": int(model_seed),
            "selector_seed": int(sel_seed),
            "split_id": tx_bundle.split_id,
            "val_accuracy": None,
            "val_macro_f1": None,
            "test_accuracy": None,
            "test_macro_f1": None,
            "test_roc_auc": None,
            "selector_time": 0.0,
            "train_time": 0.0,
            "total_fit_time": 0.0,
            "epochs_run": None,
            "best_epoch": None,
            "n_params": None,
            "selected_original_count": None,
            "selected_noise_count": None,
            "config_id": config_id,
            "git_commit": str(env_meta["git_commit"]),
            "environment_id": str(env_meta["environment_id"]),
            "device": device,
            "status": "failed",
            "notes": f"budget_ratio={q};budget_tag={q_tag}",
        }
        base_meta = {
            "study": "extended",
            "study_block": "e4",
            "phase": "final",
            "status": "failed",
            "scientific_cell_key": cell_key,
            "execution_key": exec_key,
            "attempt_id": attempt_id,
            "candidate_id": cand_id,
            "effective_model_config_hash": eff_hash,
            "raw_snapshot_id": str(ctx["provenance"]["raw_snapshot_sha256"]),
            "dataset_snapshot_id": ds_snapshot,
            "parent_split_id": tx_bundle.split_id,
            "subset_id": subset_id,
            "budget_ratio": float(q),
            "budget_tag": q_tag,
            "input_dim": k,
            "actual_noise_ratio": float(noisy_train_val.actual_noise_ratio),
            "noise_fingerprint": expected_fps,
            "seed_stream_manifest": {"noise": {s: int(v) for s, v in n_seeds.items()}, "model_seed": int(model_seed), "selector_seed": int(sel_seed)},
            "selected_features_path": sel_rel,
            "cpu_threads": cpu_threads,
            "freeze_manifest_config_id": config_id,
            "freeze_manifest_config_sha256": str(manifest["config_sha256"]),
            "freeze_manifest_git_commit": str(manifest["git_commit"]),
        }

        try:
            if model_id == "rf_filter":
                sel_info = slice_rf_ranking_for_budget(src_ranking_entry, k=k, feature_names=noisy_train_val.feature_names)  # type: ignore[arg-type]
            else:
                sel_info = select_e4_random_for_budget(tx_bundle.d0, dn_expected, k, sel_seed, noisy_train_val.feature_names)

            sel_payload = {
                "study": "extended",
                "study_block": "e4",
                "phase": "final",
                "run_id": run_id,
                "dataset": ds,
                "condition": cond,
                "budget_ratio": float(q),
                "budget_tag": q_tag,
                "d0": tx_bundle.d0,
                "dn": dn_expected,
                "k": k,
                **sel_info,
            }
            write_selected_features_atomic(sel_path, sel_payload)

            X_tr_sel = apply_selected_features(noisy_train_val.X_train, sel_info["selected_indices"])
            X_va_sel = apply_selected_features(noisy_train_val.X_val, sel_info["selected_indices"])
            X_te_sel = apply_selected_features(X_test_noisy, sel_info["selected_indices"])

            fit_res = train_mlp(
                X_train=X_tr_sel,
                y_train=noisy_train_val.y_train,
                X_val=X_va_sel,
                y_val=noisy_train_val.y_val,
                mlp_arch_cfg=mlp_arch,
                mlp_train_cfg=mlp_train_cfg,
                model_seed=model_seed,
                device=device,
                cpu_threads=cpu_threads,
                labels=labels,
                zero_division=zero_div,
                model_id=model_id,
            )
            test_metrics = evaluate_model(
                fit_res.model,
                X_te_sel,
                ctx["holdout"].y_test,
                model_family="mlp",
                device=device,
                threshold=threshold,
                labels=labels,
                zero_division=zero_div,
            )

            diag = sel_info["diagnostics"]
            sel_oh = float(sel_info["actual_selection_slicing_overhead"])
            total_actual = sel_oh + float(fit_res.train_time)
            src_rf_t = float(sel_info["source_rf_fit_time"])
            row = {
                **base_row,
                "val_accuracy": float(fit_res.val_accuracy),
                "val_macro_f1": float(fit_res.val_macro_f1),
                "test_accuracy": float(test_metrics["accuracy"]),
                "test_macro_f1": float(test_metrics["macro_f1"]),
                "test_roc_auc": test_metrics["roc_auc"],
                "selector_time": sel_oh,
                "train_time": float(fit_res.train_time),
                "total_fit_time": total_actual,
                "epochs_run": fit_res.epochs_run,
                "best_epoch": fit_res.best_epoch,
                "n_params": int(fit_res.n_params or 0),
                "selected_original_count": int(diag["selected_original_count"]),
                "selected_noise_count": int(diag["selected_noise_count"]),
                "status": "success",
            }
            meta = {
                **base_meta,
                "status": "success",
                "val_roc_auc": fit_res.val_roc_auc,
                "val_loss": float(fit_res.val_loss),
                "n_params": int(fit_res.n_params or 0),
                "diagnostics": diag,
                "rf_fit_reused": bool(sel_info["rf_fit_reused"]),
                "source_ranking_id": sel_info.get("source_ranking_id"),
                "source_ranking_sha256": sel_info.get("source_ranking_sha256"),
                "source_ranking_path": sel_info.get("source_ranking_path"),
                "timing_breakdown": {
                    "actual_new_rf_fit_time": 0.0,
                    "actual_selection_slicing_overhead": sel_oh,
                    "historical_source_rf_fit_time": src_rf_t,
                    "estimated_standalone_end_to_end_time": src_rf_t + sel_oh + float(fit_res.train_time),
                },
            }
            write_run_record_atomic(csv_path, meta_path, row, meta, phase="final")
            successful_new_runs += 1
            results.append(row)
        except Exception:
            tb = traceback.format_exc()
            write_failed_run_atomic(csv_path, meta_path, err_path, base_row, base_meta, tb, phase="final")
            failed_cells.append({"dataset": ds, "budget_tag": q_tag, "model": model_id, "repeat_seed": rep_seed, "error_path": str(err_path)})

    batch_complete = (successful_new_runs + valid_resumed_runs == len(cells)) and len(failed_cells) == 0
    ts_utc = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    effective_batch_id = _sanitize_slug(batch_id or f"seeds_{'_'.join(str(s) for s in req_seeds)}")
    batch_log_path = logs_dir / f"batch_exec_extE4_{effective_batch_id}_{ts_utc}.json"
    summary_payload = {
        "study": "extended",
        "study_block": "e4",
        "config_id": config_id,
        "git_commit": str(manifest["git_commit"]),
        "environment_id": str(env_meta["environment_id"]),
        "frozen_scientific_scope": manifest["scope"],
        "authorized_execution_batch": {
            "batch_id": batch_id or effective_batch_id,
            "batch_auth_ref": batch_auth_ref or "unspecified",
            "requested_datasets": req_datasets,
            "requested_seeds": req_seeds,
            "run_all": bool(run_all),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "authorization_contract_note": "Operational authorization contract: freeze manifest fixes E4 scientific scope while batch parameters restrict executed subset.",
        },
        "expected_cells": len(cells),
        "successful_new_runs": successful_new_runs,
        "valid_resumed_runs": valid_resumed_runs,
        "failed_or_incomplete_cells": len(failed_cells),
        "failed_cell_details": failed_cells,
        "batch_complete": batch_complete,
        "new_rf_fits": 0,
        "wall_clock_seconds": round(float(time.perf_counter() - t0), 6),
    }
    write_json_atomic(batch_log_path, summary_payload)
    return {
        "batch_complete": batch_complete,
        "summary": summary_payload,
        "batch_log_path": str(batch_log_path),
        "results": results,
    }


def _plot_e4_figures(
    summary_e4: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    full_mlp_refs: list[dict[str, Any]],
    datasets: list[str],
    ratios: list[float],
    figures_dir: Path,
    n_expected: int,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    xs = [int(round(r * 100)) for r in ratios]

    # Figure 1: Accuracy vs budget ratio per dataset (+ full MLP reference band/line)
    fig1, axes1 = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.2), sharey=True)
    if len(datasets) == 1:
        axes1 = [axes1]
    lookup = {(r["dataset"], float(r["budget_ratio"]), r["model"]): r for r in summary_e4}
    for ax, ds in zip(axes1, datasets):
        for m_idx, (model, label, marker) in enumerate((("rf_filter", "RF-Filter MLP", "o"), ("random_selection", "Random-Selection MLP", "s"))):
            color = f"C{m_idx}"
            pts = [lookup.get((ds, q, model)) for q in ratios]
            vx = [int(round(q * 100)) for q, p in zip(ratios, pts) if p and p["test_accuracy_mean"] is not None]
            vy = [float(p["test_accuracy_mean"]) for p in pts if p and p["test_accuracy_mean"] is not None]
            if vx:
                ax.plot(vx, vy, marker=marker, color=color, label=label)
                err_pts = [
                    (int(round(q * 100)), float(p["test_accuracy_mean"]), float(p["test_accuracy_sd"]))
                    for q, p in zip(ratios, pts)
                    if p and p["test_accuracy_mean"] is not None and p["test_accuracy_sd"] is not None
                ]
                if err_pts:
                    ex, ey, ee = zip(*err_pts)
                    ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=color, capsize=3)
        mlp_vals = [float(r["test_accuracy"]) for r in full_mlp_refs if r["source_dataset"] == ds]
        if mlp_vals:
            mlp_agg = aggregate_mean_sd(mlp_vals)
            ax.axhline(mlp_agg["mean"], linestyle="--", color="gray", label="Core Full MLP (100% ref)")
        ax.set_title(f"{ds} (E4 N100, max n={n_expected})")
        ax.set_xlabel("Feature Budget q (% of 2*d0)")
        ax.set_xticks(xs)
        ax.grid(True, alpha=0.3)
    axes1[0].set_ylabel("Test Accuracy (0-1)")
    axes1[-1].legend(loc="lower right", fontsize=8)
    fig1.tight_layout()
    fig1.savefig(figures_dir / "fig1_extE4_accuracy_vs_budget.png", dpi=150)
    plt.close(fig1)

    # Figure 2: Paired deltas vs budget
    fig2, axes2 = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.2), sharey=True)
    if len(datasets) == 1:
        axes2 = [axes2]
    p_lookup = {(r["dataset"], float(r["budget_ratio"])): r for r in paired_rows}
    for ax, ds in zip(axes2, datasets):
        pts = [p_lookup.get((ds, q)) for q in ratios]
        vx_rf = [int(round(q * 100)) for q, p in zip(ratios, pts) if p and p["delta_rf_vs_full_mlp_pp_mean"] is not None]
        y_rf = [float(p["delta_rf_vs_full_mlp_pp_mean"]) for p in pts if p and p["delta_rf_vs_full_mlp_pp_mean"] is not None]
        if vx_rf:
            ax.plot(vx_rf, y_rf, marker="o", color="C0", label="Delta_RF (vs Full MLP)")
            err_rf = [
                (int(round(q * 100)), float(p["delta_rf_vs_full_mlp_pp_mean"]), float(p["delta_rf_vs_full_mlp_pp_sd"]))
                for q, p in zip(ratios, pts)
                if p and p["delta_rf_vs_full_mlp_pp_mean"] is not None and p["delta_rf_vs_full_mlp_pp_sd"] is not None
            ]
            if err_rf:
                ex, ey, ee = zip(*err_rf)
                ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor="C0", capsize=3)
        vx_rk = [int(round(q * 100)) for q, p in zip(ratios, pts) if p and p["delta_ranking_pp_mean"] is not None]
        y_rk = [float(p["delta_ranking_pp_mean"]) for p in pts if p and p["delta_ranking_pp_mean"] is not None]
        if vx_rk:
            ax.plot(vx_rk, y_rk, marker="^", color="C1", label="Delta_Ranking (vs Random)")
            err_rk = [
                (int(round(q * 100)), float(p["delta_ranking_pp_mean"]), float(p["delta_ranking_pp_sd"]))
                for q, p in zip(ratios, pts)
                if p and p["delta_ranking_pp_mean"] is not None and p["delta_ranking_pp_sd"] is not None
            ]
            if err_rk:
                ex, ey, ee = zip(*err_rk)
                ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor="C1", capsize=3)
        ax.axhline(0.0, linestyle=":", color="black", linewidth=1.0)
        ax.set_title(f"{ds} Paired Deltas (pp)")
        ax.set_xlabel("Feature Budget q (%)")
        ax.set_xticks(xs)
        ax.grid(True, alpha=0.3)
    axes2[0].set_ylabel("Accuracy Difference (pp)")
    axes2[-1].legend(loc="best", fontsize=8)
    fig2.tight_layout()
    fig2.savefig(figures_dir / "fig2_extE4_paired_deltas_vs_budget.png", dpi=150)
    plt.close(fig2)

    # Figure 3: Selector Diagnostics (Retention & Rejection vs budget)
    fig3, axes3 = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.2), sharey=True)
    if len(datasets) == 1:
        axes3 = [axes3]
    d_lookup = {(r["dataset"], float(r["budget_ratio"]), r["model"]): r for r in diag_rows}
    for ax, ds in zip(axes3, datasets):
        for m_idx, (model, label, marker) in enumerate((("rf_filter", "RF Retention", "o"), ("random_selection", "Random Retention", "s"))):
            color = f"C{m_idx}"
            pts = [d_lookup.get((ds, q, model)) for q in ratios]
            vx = [int(round(q * 100)) for q, p in zip(ratios, pts) if p and p["retention_mean"] is not None]
            vy = [float(p["retention_mean"]) for p in pts if p and p["retention_mean"] is not None]
            if vx:
                ax.plot(vx, vy, marker=marker, color=color, label=label)
                err_pts = [
                    (int(round(q * 100)), float(p["retention_mean"]), float(p["retention_sd"]))
                    for q, p in zip(ratios, pts)
                    if p and p["retention_mean"] is not None and p["retention_sd"] is not None
                ]
                if err_pts:
                    ex, ey, ee = zip(*err_pts)
                    ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=color, capsize=3)
        ax.plot(xs, [r for r in ratios], linestyle="--", color="gray", label="Expected Random Ret.")
        ax.set_title(f"{ds} Selector Diagnostics")
        ax.set_xlabel("Feature Budget q (%)")
        ax.set_xticks(xs)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
    axes3[0].set_ylabel("Original Retention Rate (0-1)")
    axes3[-1].legend(loc="lower right", fontsize=8)
    fig3.tight_layout()
    fig3.savefig(figures_dir / "fig3_extE4_selector_diagnostics.png", dpi=150)
    plt.close(fig3)


def analyze_block_e4_results(
    freeze_manifest_path: Path,
    cfg: dict[str, Any],
    raw_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate Block E4 final runs against historical freeze manifest & verified Core 50%/full references, then export E4 summaries and figures."""
    output_root = _assert_block_e4(cfg)
    root = (repo_root or Path.cwd()).resolve()
    env_meta = collect_environment_metadata(device=str(cfg["execution"]["default_device"]), cpu_threads=int(cfg["execution"]["cpu_threads"]), repo_root=root)

    audit = audit_e4_core_sources(cfg=cfg, repo_root=root, verify_actual_dataset_snapshots=False)
    if audit["status"] != "PASS":
        raise ValueError(f"EV4.1 Core source audit failed during E4 analysis: {audit['issues'][:3]}")
    expected_deps = collect_block_e4_dependency_fingerprints(cfg=cfg, repo_root=root, verify_actual_dataset_snapshots=False)

    manifest = validate_extension_freeze_manifest(
        manifest_path=freeze_manifest_path,
        cfg=cfg,
        requested_block="e4",
        requested_scope={"datasets": list(cfg["datasets"].keys()), "repeat_seeds": list(cfg["seeds"]["repeat_seeds"])},
        env_meta=env_meta,
        mode="historical",
        expected_dependency_fingerprints=expected_deps,
        repo_root=root,
    )

    safe_raw_dir = resolve_safe_extension_path(raw_dir or cfg["paths"]["raw_dir"], output_root, repo_root=root)
    if out_dir is not None:
        safe_out_root = resolve_safe_extension_path(out_dir, output_root, repo_root=root)
        safe_summary_dir = safe_out_root / "summary"
        safe_figures_dir = safe_out_root / "figures"
    else:
        safe_summary_dir = resolve_safe_extension_path(cfg["paths"]["summary_dir"], output_root, repo_root=root)
        safe_figures_dir = resolve_safe_extension_path(cfg["paths"]["figures_dir"], output_root, repo_root=root)

    scope = manifest["scope"]
    deps = manifest["dependency_fingerprints"]
    datasets = [str(d) for d in scope["datasets"]]
    seeds = [int(s) for s in scope["repeat_seeds"]]
    ratios = [float(r) for r in scope["budget_ratios"]]
    d0_map = {ds: int(deps["n_features"][ds]) for ds in datasets}
    expected_new_list = enumerate_e4_new_cells(cfg, d0_map=d0_map, datasets=datasets, seeds=seeds)
    expected_new_set = {
        (c["dataset"], float(c["budget_ratio"]), c["model"], int(c["repeat_seed"])) for c in expected_new_list
    }
    approved_envs = set(manifest["approved_environments"])
    scheme = str(cfg["seed_scheme_version"])
    cond = str(cfg["e4"]["condition"])
    sel_exp_sem = str(cfg["e4"].get("selector_seed_experiment_semantic", "E2"))

    accepted: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    failed_excluded = 0
    failed_cells_seen: set[tuple[str, float, str, int]] = set()

    if safe_raw_dir.exists():
        for csv_path in sorted(safe_raw_dir.glob("*.csv")):
            validated, issue_type, issue_detail, failed_ct = _validate_e4_final_record(
                csv_path=csv_path,
                cfg=cfg,
                manifest=manifest,
                audit=audit,
                output_root=output_root,
                expected_new_set=expected_new_set,
                repo_root=root,
            )
            if issue_type is not None or validated is None:
                if issue_type == "failed_or_incomplete_excluded":
                    failed_excluded += 1
                    if failed_ct is not None:
                        failed_cells_seen.add((failed_ct[0], round(failed_ct[1], 4), failed_ct[2], failed_ct[3]))
                issues.append({"issue_type": str(issue_type), "file": str(csv_path), "detail": str(issue_detail)})
                continue
            accepted.append(validated)

    # Conflict & noise consistency checks
    by_cell: dict[tuple[str, float, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in accepted:
        by_cell[r["cell_tuple"]].append(r)

    unique_records: list[dict[str, Any]] = []
    conflicting_excluded = 0
    for c_key, grp in sorted(by_cell.items()):
        if len(grp) > 1:
            conflicting_excluded += len(grp)
            issues.append({"issue_type": "duplicate_cell_conflict", "file": ";".join(x["run_id"] for x in grp), "detail": f"Multiple valid files for {c_key} (quarantined)"})
            continue
        unique_records.append(grp[0])

    # Cross-model noise fingerprint check within (ds, seed) (plus core anchors!)
    by_ds_seed: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in unique_records:
        by_ds_seed[(r["dataset"], int(r["repeat_seed"]))].append(r)
    clean_new_records: list[dict[str, Any]] = []
    for (ds, s), grp in sorted(by_ds_seed.items()):
        fps = {json.dumps(r["noise_fingerprint"], sort_keys=True) for r in grp}
        core_fp = json.dumps(audit["full_mlp_n100_refs"][f"{ds}_seed{s}"]["source_noise_fingerprint"], sort_keys=True)
        if len(fps) > 1 or (fps and next(iter(fps)) != core_fp):
            conflicting_excluded += len(grp)
            issues.append({"issue_type": "noise_fingerprint_mismatch", "file": ";".join(x["run_id"] for x in grp), "detail": f"Noise fingerprint mismatch vs peer/Core for {(ds, s)}"})
            continue
        clean_new_records.extend(grp)

    present_cells = {r["cell_tuple"] for r in clean_new_records}
    n_missing_new = 0
    unresolved_failed = 0
    for c in expected_new_list:
        ct = (c["dataset"], float(c["budget_ratio"]), c["model"], int(c["repeat_seed"]))
        if ct not in present_cells:
            n_missing_new += 1
            issues.append({"issue_type": "missing_unique_cell", "file": "NA", "detail": str(ct)})
        if (c["dataset"], round(float(c["budget_ratio"]), 4), c["model"], int(c["repeat_seed"])) in failed_cells_seen and ct not in present_cells:
            unresolved_failed += 1

    # Assemble 18 verified Core 50% source budget references (NEVER fake raw records or credit historical work as new E4 overhead)
    anchor_rows: list[dict[str, Any]] = []
    anchor_q = float(cfg["e4"]["anchor_budget_ratio"])
    for a in enumerate_e4_source_budget_anchors(cfg, d0_map):
        ds, model_id, s = a["dataset"], a["model"], int(a["repeat_seed"])
        cell_tag = f"{ds}_seed{s}"
        src = audit["rf_50pct_anchors"][cell_tag] if model_id == "rf_filter" else audit["random_50pct_anchors"][cell_tag]
        anchor_rows.append({
            "run_id": f"src_core_{src['source_run_id']}",
            "is_source_reference": True,
            "source_study": "core",
            "source_run_id": src["source_run_id"],
            "source_config_id": src["source_config_id"],
            "source_commit": src["source_commit"],
            "source_scientific_cell_key": src["source_scientific_cell_key"],
            "source_execution_key": src["source_execution_key"],
            "source_artifact_sha256": src["source_csv_sha256"],
            "source_ranking_id": src.get("source_ranking_id", "NA"),
            "equivalence_status": src["equivalence_status"],
            "dataset": ds,
            "openml_id": int(cfg["datasets"][ds]["openml_id"]),
            "budget_ratio": anchor_q,
            "budget_tag": format_budget_tag(anchor_q),
            "model": model_id,
            "condition": cond,
            "d0": int(a["d0"]),
            "dn": int(a["dn"]),
            "k": int(a["k"]),
            "input_dim": int(a["k"]),
            "n_params": int(src["n_params"]),
            "n_train": int(src["n_train"]),
            "repeat_seed": s,
            "split_id": src["source_split_id"],
            "subset_id": src["source_subset_id"],
            "environment_id": src["source_environment_id"],
            "val_accuracy": float(src["val_accuracy"]),
            "val_macro_f1": float(src["val_macro_f1"]),
            "test_accuracy": float(src["test_accuracy"]),
            "test_macro_f1": float(src["test_macro_f1"]),
            "test_roc_auc": float(src["test_roc_auc"]),
            "actual_new_rf_fit_time": 0.0,
            "actual_new_selection_slicing_overhead": 0.0,
            "actual_new_predictor_train_time": 0.0,
            "historical_source_rf_fit_time": float(src.get("source_rf_fit_time", 0.0)),
            "historical_source_selector_time": 0.0 if model_id == "rf_filter" else float(src["selector_time"]),
            "historical_source_train_time": float(src["train_time"]),
            "estimated_standalone_per_config_pipeline_time": float(src["total_fit_time"]),
            "rf_fit_reused": True if model_id == "rf_filter" else False,
            "random_subsets_nested": False if model_id == "random_selection" else "NA",
            "selected_original_count": int(src["selected_original_count"]),
            "selected_noise_count": int(src["selected_noise_count"]),
            "original_retention": float(src["original_retention"]),
            "noise_rejection": float(src["noise_rejection"]),
            "expected_random_retention": float(src["expected_random_retention"]),
            "expected_random_rejection": float(src["expected_random_rejection"]),
        })

    logical_budget_rows = sorted(
        clean_new_records + anchor_rows,
        key=lambda r: (datasets.index(r["dataset"]), ratios.index(float(r["budget_ratio"])), list(cfg["e4"]["models"]).index(r["model"]), int(r["repeat_seed"])),
    )

    full_mlp_rows = [
        {
            "run_id": f"src_core_{audit['full_mlp_n100_refs'][f'{r['dataset']}_seed{r['repeat_seed']}']['source_run_id']}",
            "is_source_reference": True,
            "source_study": "core",
            **audit["full_mlp_n100_refs"][f"{r['dataset']}_seed{r['repeat_seed']}"],
        }
        for r in enumerate_e4_full_mlp_references(cfg, d0_map)
    ]

    # Summaries
    summary_e4: list[dict[str, Any]] = []
    for ds in datasets:
        d0 = d0_map[ds]
        dn = compute_dn(d0, cond)
        for q in ratios:
            k_q = compute_e4_k(d0, dn, q)
            for model_id in cfg["e4"]["models"]:
                grp = [r for r in logical_budget_rows if r["dataset"] == ds and abs(float(r["budget_ratio"]) - q) <= 1e-9 and r["model"] == model_id]
                acc_a = aggregate_mean_sd([r["test_accuracy"] for r in grp])
                f1_a = aggregate_mean_sd([r["test_macro_f1"] for r in grp])
                auc_a = aggregate_mean_sd([r["test_roc_auc"] for r in grp])
                summary_e4.append({
                    "dataset": ds,
                    "budget_ratio": float(q),
                    "budget_tag": format_budget_tag(q),
                    "k": k_q,
                    "input_dim": k_q,
                    "n_params": expected_mlp_n_params(k_q, cfg["models"]["selected"][ds]["mlp"]["hidden_dims"]),
                    "model": model_id,
                    "is_source_reference": abs(float(q) - anchor_q) <= 1e-9,
                    "n_valid": acc_a["n"],
                    "n_expected": len(seeds),
                    "test_accuracy_mean": acc_a["mean"],
                    "test_accuracy_sd": acc_a["sd"],
                    "test_macro_f1_mean": f1_a["mean"],
                    "test_macro_f1_sd": f1_a["sd"],
                    "test_roc_auc_mean": auc_a["mean"],
                    "test_roc_auc_sd": auc_a["sd"],
                })

    full_mlp_by_key = {(r["source_dataset"], int(r["source_repeat_seed"])): float(r["test_accuracy"]) for r in full_mlp_rows}
    cell_lookup = {(r["dataset"], float(r["budget_ratio"]), r["model"], int(r["repeat_seed"])): r for r in logical_budget_rows}

    paired_rows: list[dict[str, Any]] = []
    for ds in datasets:
        d0 = d0_map[ds]
        dn = compute_dn(d0, cond)
        for q in ratios:
            k_q = compute_e4_k(d0, dn, q)
            drf_vals: list[float] = []
            drk_vals: list[float] = []
            for s in seeds:
                rf_r = cell_lookup.get((ds, q, "rf_filter", s))
                rn_r = cell_lookup.get((ds, q, "random_selection", s))
                full_acc = full_mlp_by_key.get((ds, s))
                if rf_r and rn_r and full_acc is not None:
                    d_rf, d_rk = compute_paired_deltas(rf_r["test_accuracy"], full_acc, rn_r["test_accuracy"])
                    drf_vals.append(d_rf)
                    drk_vals.append(d_rk)
            rf_a = aggregate_mean_sd(drf_vals)
            rk_a = aggregate_mean_sd(drk_vals)
            paired_rows.append({
                "dataset": ds,
                "budget_ratio": float(q),
                "budget_tag": format_budget_tag(q),
                "k": k_q,
                "n_matched": rf_a["n"],
                "n_expected": len(seeds),
                "delta_rf_vs_full_mlp_pp_mean": rf_a["mean"],
                "delta_rf_vs_full_mlp_pp_sd": rf_a["sd"],
                "delta_ranking_pp_mean": rk_a["mean"],
                "delta_ranking_pp_sd": rk_a["sd"],
            })

    diag_runtime_rows: list[dict[str, Any]] = []
    for ds in datasets:
        d0 = d0_map[ds]
        dn = compute_dn(d0, cond)
        for q in ratios:
            k_q = compute_e4_k(d0, dn, q)
            for model_id in cfg["e4"]["models"]:
                grp = [r for r in logical_budget_rows if r["dataset"] == ds and abs(float(r["budget_ratio"]) - q) <= 1e-9 and r["model"] == model_id]
                if not grp:
                    continue
                ret_a = aggregate_mean_sd([r["original_retention"] for r in grp])
                rej_a = aggregate_mean_sd([r["noise_rejection"] for r in grp])
                rf_new_a = aggregate_mean_sd([r["actual_new_rf_fit_time"] for r in grp])
                oh_new_a = aggregate_mean_sd([r["actual_new_selection_slicing_overhead"] for r in grp])
                trn_new_a = aggregate_mean_sd([r["actual_new_predictor_train_time"] for r in grp])
                src_rf_a = aggregate_mean_sd([r["historical_source_rf_fit_time"] for r in grp])
                src_sel_a = aggregate_mean_sd([r["historical_source_selector_time"] for r in grp])
                src_trn_a = aggregate_mean_sd([r["historical_source_train_time"] for r in grp])
                e2e_a = aggregate_mean_sd([r["estimated_standalone_per_config_pipeline_time"] for r in grp])
                diag_runtime_rows.append({
                    "dataset": ds,
                    "budget_ratio": float(q),
                    "budget_tag": format_budget_tag(q),
                    "k": k_q,
                    "model": model_id,
                    "is_source_reference": abs(float(q) - anchor_q) <= 1e-9,
                    "n_records": len(grp),
                    "retention_mean": ret_a["mean"],
                    "retention_sd": ret_a["sd"],
                    "rejection_mean": rej_a["mean"],
                    "rejection_sd": rej_a["sd"],
                    "expected_random_retention": grp[0]["expected_random_retention"],
                    "expected_random_rejection": grp[0]["expected_random_rejection"],
                    "actual_new_rf_fit_time_mean": rf_new_a["mean"],
                    "actual_new_selection_slicing_overhead_mean": oh_new_a["mean"],
                    "actual_new_predictor_train_time_mean": trn_new_a["mean"],
                    "historical_source_rf_fit_time_mean": src_rf_a["mean"],
                    "historical_source_selector_time_mean": src_sel_a["mean"],
                    "historical_source_train_time_mean": src_trn_a["mean"],
                    "estimated_standalone_per_config_pipeline_time_mean": e2e_a["mean"],
                })

    logical_cols = [
        "run_id", "is_source_reference", "source_study", "source_run_id", "source_config_id", "source_commit",
        "source_scientific_cell_key", "source_execution_key", "source_artifact_sha256", "source_ranking_id", "equivalence_status",
        "dataset", "openml_id", "budget_ratio", "budget_tag", "model", "condition", "d0", "dn", "k", "input_dim", "n_params",
        "n_train", "repeat_seed", "split_id", "subset_id", "environment_id", "val_accuracy", "val_macro_f1",
        "test_accuracy", "test_macro_f1", "test_roc_auc", "actual_new_rf_fit_time", "actual_new_selection_slicing_overhead",
        "actual_new_predictor_train_time", "historical_source_rf_fit_time", "historical_source_selector_time",
        "historical_source_train_time", "estimated_standalone_per_config_pipeline_time",
        "rf_fit_reused", "random_subsets_nested", "selected_original_count", "selected_noise_count",
        "original_retention", "noise_rejection", "expected_random_retention", "expected_random_rejection",
    ]
    write_csv_atomic(safe_summary_dir / "logical_budget_results.csv", logical_cols, logical_budget_rows)
    full_mlp_cols = [
        "run_id", "is_source_reference", "source_study", "source_dataset", "source_repeat_seed", "source_run_id",
        "source_config_id", "source_commit", "source_scientific_cell_key", "source_execution_key",
        "source_csv_sha256", "source_meta_sha256", "equivalence_status", "d0", "dn", "k", "n_params", "n_train",
        "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_roc_auc", "train_time", "total_fit_time",
    ]
    write_csv_atomic(safe_summary_dir / "full_mlp_references.csv", full_mlp_cols, full_mlp_rows)
    write_csv_atomic(
        safe_summary_dir / "summary_e4.csv",
        ["dataset", "budget_ratio", "budget_tag", "k", "input_dim", "n_params", "model", "is_source_reference", "n_valid", "n_expected", "test_accuracy_mean", "test_accuracy_sd", "test_macro_f1_mean", "test_macro_f1_sd", "test_roc_auc_mean", "test_roc_auc_sd"],
        summary_e4,
    )
    write_csv_atomic(
        safe_summary_dir / "paired_comparisons_e4.csv",
        ["dataset", "budget_ratio", "budget_tag", "k", "n_matched", "n_expected", "delta_rf_vs_full_mlp_pp_mean", "delta_rf_vs_full_mlp_pp_sd", "delta_ranking_pp_mean", "delta_ranking_pp_sd"],
        paired_rows,
    )
    write_csv_atomic(
        safe_summary_dir / "diagnostics_and_runtime_e4.csv",
        ["dataset", "budget_ratio", "budget_tag", "k", "model", "is_source_reference", "n_records", "retention_mean", "retention_sd", "rejection_mean", "rejection_sd", "expected_random_retention", "expected_random_rejection", "actual_new_rf_fit_time_mean", "actual_new_selection_slicing_overhead_mean", "actual_new_predictor_train_time_mean", "historical_source_rf_fit_time_mean", "historical_source_selector_time_mean", "historical_source_train_time_mean", "estimated_standalone_per_config_pipeline_time_mean"],
        diag_runtime_rows,
    )
    write_csv_atomic(safe_summary_dir / "missing_and_conflicts_report.csv", ["issue_type", "file", "detail"], issues)

    _plot_e4_figures(summary_e4, paired_rows, diag_runtime_rows, full_mlp_rows, datasets, ratios, safe_figures_dir, len(seeds))

    # Timing breakdown without double-counting historical RF or historical Random Selection costs (E4-F5)
    actual_new_rf_time = sum(float(r["actual_new_rf_fit_time"]) for r in clean_new_records)
    actual_new_slicing_overhead = sum(float(r["actual_new_selection_slicing_overhead"]) for r in clean_new_records)
    actual_new_train_time = sum(float(r["actual_new_predictor_train_time"]) for r in clean_new_records)
    actual_incremental_total = actual_new_rf_time + actual_new_slicing_overhead + actual_new_train_time

    unique_source_rf_time = sum(float(v["source_rf_fit_time"]) for v in audit["rf_rankings"].values())
    hist_rand_sel_time = sum(float(r["historical_source_selector_time"]) for r in anchor_rows)
    hist_50_train_time = sum(float(r["historical_source_train_time"]) for r in anchor_rows)
    hist_full_mlp_train_time = sum(float(r["train_time"]) for r in full_mlp_rows)

    est_per_config_sum = sum(float(r["estimated_standalone_per_config_pipeline_time"]) for r in logical_budget_rows)
    est_sweep_with_reuse = (
        unique_source_rf_time + actual_new_slicing_overhead + hist_rand_sel_time + actual_new_train_time + hist_50_train_time
    )

    blocking_issues = [i for i in issues if i["issue_type"] not in E4_NON_BLOCKING_ISSUE_TYPES]
    n_blocking = len(blocking_issues)
    is_complete = (len(clean_new_records) == len(expected_new_list) and n_missing_new == 0 and len(anchor_rows) == 18 and len(full_mlp_rows) == 9)
    if n_blocking > 0 or unresolved_failed > 0:
        audit_status = "FAIL_CONFLICTS_OR_INVALID"
    elif is_complete:
        audit_status = "FULL_MATRIX_PASS"
    elif clean_new_records:
        audit_status = "PARTIAL_BATCH_VALID"
    else:
        audit_status = "EMPTY"

    summary_payload = {
        "study": "extended",
        "study_block": "e4",
        "config_id": manifest["config_id"],
        "matrix_completeness": "COMPLETE" if is_complete else "PARTIAL",
        "audit_status": audit_status,
        "expected_new_records": len(expected_new_list),
        "n_new_unique_records": len(clean_new_records),
        "n_new_rf_selector_fits": 0,
        "n_new_selected_feature_jsons": len(clean_new_records),
        "n_source_core_50pct_anchors": len(anchor_rows),
        "n_logical_budget_rows": len(logical_budget_rows),
        "n_source_core_full_mlp_references": len(full_mlp_rows),
        "n_missing_new_cells": n_missing_new,
        "n_failed_records_excluded": failed_excluded,
        "n_unresolved_failed_cells": unresolved_failed,
        "n_conflicting_records_excluded": conflicting_excluded,
        "n_blocking_issues": n_blocking,
        "n_issues": len(issues),
        "timing_summary": {
            "actual_incremental_e4_compute": {
                "actual_new_rf_fit_seconds": actual_new_rf_time,
                "actual_new_selection_slicing_overhead_seconds": actual_new_slicing_overhead,
                "actual_new_predictor_train_seconds": actual_new_train_time,
                "total_actual_incremental_seconds": actual_incremental_total,
            },
            "historical_source_compute": {
                "unique_historical_source_rf_fit_seconds_once": unique_source_rf_time,
                "historical_source_random_selector_seconds": hist_rand_sel_time,
                "historical_source_50pct_predictor_train_seconds": hist_50_train_time,
                "historical_source_full_mlp_train_seconds_separate": hist_full_mlp_train_time,
            },
            "estimated_standalone_per_config_sum_seconds": est_per_config_sum,
            "estimated_full_budget_sweep_with_ranking_reuse_seconds": est_sweep_with_reuse,
        },
        "summary_dir": str(safe_summary_dir),
        "figures_dir": str(safe_figures_dir),
    }
    write_json_atomic(safe_summary_dir / "audit_summary.json", summary_payload)
    return summary_payload
