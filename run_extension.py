"""Isolated CLI entrypoint for Extended Study (blocks a, e3, e4) — never mutates core artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data import fetch_openml_dataset, inspect_dataset
from src.ext_config import (
    build_block_a_artifact_inventory,
    build_block_a_freeze_scope,
    build_block_e3_artifact_inventory,
    build_block_e3_freeze_scope,
    build_block_e4_artifact_inventory,
    build_block_e4_freeze_scope,
    build_core_artifact_inventory,
    collect_block_a_dependency_fingerprints,
    generate_extension_freeze_manifest,
    load_extension_config,
    resolve_safe_extension_path,
    summarize_extension_block_matrix,
    verify_block_a_artifact_inventory,
    verify_block_e3_artifact_inventory,
    verify_block_e4_artifact_inventory,
    verify_core_artifact_inventory,
)
from src.ext_e3 import (
    audit_e3_core_10k_sources,
    build_proposed_freeze_e3_preview,
    collect_block_e3_dependency_fingerprints,
    run_block_e3_benchmark,
    run_block_e3_final,
)
from src.ext_e4 import (
    audit_e4_core_sources,
    build_proposed_freeze_e4_preview,
    collect_block_e4_dependency_fingerprints,
    run_block_e4_final,
    run_block_e4_smoke,
)
from src.ext_runner import run_block_a_final, run_block_a_pilot, run_block_a_tuning
from src.config import collect_environment_metadata
from src.storage import write_json_atomic


def run_extension_preflight(dataset_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fetch OpenML dataset into shared cache and write preflight/split manifests strictly inside block A."""
    if cfg.get("study_block") != "a":
        raise ValueError("Extension --preflight is scoped to Block A new datasets only.")
    ds_map = cfg.get("datasets", {})
    if dataset_name not in ds_map:
        raise KeyError(f"Dataset {dataset_name!r} not in Block A config; available: {sorted(ds_map.keys())}")

    openml_id = int(ds_map[dataset_name]["openml_id"])
    output_root = cfg["paths"]["output_root"]
    cache_dir = resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache")
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root)

    X_df, y_series, openml_meta = fetch_openml_dataset(openml_id=openml_id, cache_dir=cache_dir)
    report, split_manifest = inspect_dataset(
        dataset_name=dataset_name,
        X_df=X_df,
        y_series=y_series,
        openml_meta=openml_meta,
        cfg=cfg,
    )

    # Extra read-only diagnostic check for repeated extreme / negative sentinel candidates (like -999.0).
    numeric_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
    sentinel_scan: dict[str, Any] = {}
    if numeric_cols:
        arr = X_df[numeric_cols].to_numpy(dtype=np.float64, copy=False)
        for cand in (-999.0, -9999.0, -1.0):
            all_mask = (arr == cand).all(axis=1)
            any_mask = (arr == cand).any(axis=1)
            sentinel_scan[str(cand)] = {
                "n_all_sentinel_rows": int(all_mask.sum()),
                "n_any_sentinel_rows": int(any_mask.sum()),
            }
    report["sentinel_scan"] = sentinel_scan
    report["environment"] = collect_environment_metadata(
        device=str(cfg["execution"]["default_device"]),
        cpu_threads=int(cfg["execution"]["cpu_threads"]),
    )

    preflight_path = resolve_safe_extension_path(
        Path(cfg["paths"]["manifests_dir"]) / f"preflight_{dataset_name}.json",
        output_root,
    )
    write_json_atomic(preflight_path, report)

    split_path_str: str | None = None
    if split_manifest is not None:
        split_path = resolve_safe_extension_path(
            Path(cfg["paths"]["manifests_dir"]) / f"split_{dataset_name}.json",
            output_root,
        )
        write_json_atomic(
            split_path,
            {
                "dataset": dataset_name,
                "openml_id": openml_id,
                "raw_snapshot_sha256": report["raw_snapshot_sha256"],
                "processed_snapshot_sha256": report["processed_snapshot_sha256"],
                "snapshot_sha256": report["processed_snapshot_sha256"],
                "duplicate_policy": report["deduplication"]["duplicate_policy"],
                "n_rows_raw": report["deduplication"]["n_rows_raw"],
                "n_rows_processed": report["deduplication"]["n_rows_processed"],
                "n_rows_dropped": report["deduplication"]["n_rows_dropped"],
                **split_manifest,
            },
        )
        split_path_str = str(split_path)

    compact = {
        "dataset": report["dataset"],
        "openml": report["openml"],
        "raw_snapshot_sha256": report["raw_snapshot_sha256"],
        "processed_snapshot_sha256": report["processed_snapshot_sha256"],
        "n_samples_raw": report["n_samples_raw"],
        "n_samples": report["n_samples"],
        "n_features": report["n_features"],
        "non_numeric_columns": report["non_numeric_columns"],
        "missing_values_total": report["missing_values_total"],
        "non_finite_total": report["non_finite_total"],
        "constant_columns": report["constant_columns"],
        "target": report["target"],
        "raw_duplicates": report["raw_duplicates"],
        "splits": report["splits"],
        "duplicates_cross_split": (report["duplicates"] or {}).get("cross_split"),
        "sentinel_scan": sentinel_scan,
        "integrity_flags": report["integrity_flags"],
        "requires_d6_decision": report["requires_d6_decision"],
        "preflight_manifest": str(preflight_path),
        "split_manifest": split_path_str,
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated Extended Study CLI (blocks a, e3, e4). Never modifies core artifacts."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--dry-run", action="store_true", help="Print expected extension matrix counts without running.")
    mode_group.add_argument("--preflight", action="store_true", help="Fetch and inspect new Block A dataset schema/duplicates only.")
    mode_group.add_argument("--core-inventory", action="store_true", help="Build full 7-category SHA-256 inventory of core artifacts.")
    mode_group.add_argument("--verify-core-inventory", action="store_true", help="Verify core artifacts against saved SHA-256 baseline.")
    mode_group.add_argument("--block-a-inventory", action="store_true", help="Build immutable SHA-256 inventory of Block A artifacts.")
    mode_group.add_argument("--verify-block-a-inventory", action="store_true", help="Verify Block A artifacts against saved SHA-256 baseline.")
    mode_group.add_argument("--block-e4-inventory", action="store_true", help="Build immutable SHA-256 inventory of Block E4 artifacts.")
    mode_group.add_argument("--verify-block-e4-inventory", action="store_true", help="Verify Block E4 artifacts against saved SHA-256 baseline.")
    mode_group.add_argument("--block-e3-inventory", action="store_true", help="Build immutable SHA-256 inventory of Block E3 artifacts.")
    mode_group.add_argument("--verify-block-e3-inventory", action="store_true", help="Verify Block E3 artifacts against saved SHA-256 baseline.")
    mode_group.add_argument("--audit-sources", action="store_true", help="Run read-only Core source equivalence audit (E3/E4).")
    mode_group.add_argument("--preview-freeze-proposal", action="store_true", help="Write non-authoritative proposed freeze preview (frozen=false).")
    mode_group.add_argument("--tune", action="store_true", help="Run Block A validation-only tuning (pending X2 authorization).")
    mode_group.add_argument("--pilot", action="store_true", help="Run validation-only extension pilot / E4 smoke test.")
    mode_group.add_argument("--benchmark", action="store_true", help="Run X3 validation-only full-data benchmark (pending X3 authorization).")
    mode_group.add_argument("--generate-freeze-manifest", action="store_true", help="Generate block-scoped post-commit freeze manifest.")
    mode_group.add_argument("--final", action="store_true", help="Run authorized block final evaluation (fail-closed).")

    parser.add_argument("--block", default=None, choices=("a", "e3", "e4"), help="Extension block ID (required for block operations).")
    parser.add_argument("--config", default=None, help="Path to block YAML config (defaults to configs/extension_<block>.yaml).")
    parser.add_argument("--dataset", default=None, help="Target dataset name.")
    parser.add_argument("--size", default=None, help="Target E3 subset size label (e.g., 5k, full).")
    parser.add_argument("--seed", type=int, default=None, help="Single repeat seed (e.g., 42, 21, 84).")
    parser.add_argument("--seeds", default=None, help="Comma-separated repeat seeds for authorized batch (e.g., 21,84).")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="Compute device.")
    parser.add_argument("--resume", action="store_true", help="Skip completed valid runs matching execution_key.")
    parser.add_argument("--all", action="store_true", help="Run all approved cells in block freeze manifest.")
    parser.add_argument("--batch-id", default="", help="Human-authorized execution batch label (F3, recorded in batch log).")
    parser.add_argument("--batch-auth-ref", default="", help="Batch authorization reference (F3, recorded in batch log).")
    parser.add_argument("--approved-by", default="", help="Human Technical Lead name for --generate-freeze-manifest.")
    parser.add_argument("--decisions-ref", default="", help="EXTENSION_DECISIONS.md reference for --generate-freeze-manifest.")
    parser.add_argument("--baseline", default="results/extended/logs/core_inventory_baseline.json", help="Baseline inventory JSON path.")
    parser.add_argument("--out", default=None, help="Output JSON path for inventory or block freeze manifest.")
    parser.add_argument("--external-backup", default=None, help="Optional explicit path to external core backup ZIP.")
    parser.add_argument("--freeze-manifest", default=None, help="Block freeze manifest path (required for --final).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ext_backup = Path(args.external_backup) if args.external_backup else None

    if args.core_inventory:
        target_out = args.out or "results/extended/logs/core_inventory_baseline.json"
        out_path = resolve_safe_extension_path(target_out, "results/extended")
        inv = (
            build_core_artifact_inventory(external_backup_path=ext_backup)
            if ext_backup is not None
            else build_core_artifact_inventory()
        )
        write_json_atomic(out_path, inv)
        print(json.dumps({"status": "WROTE", "out": str(out_path), "core_file_count": inv["core_file_count"], "external_backup": inv["external_backup"]}, indent=2))
        return 0

    if args.verify_core_inventory:
        base_path = resolve_safe_extension_path(args.baseline, "results/extended")
        res = (
            verify_core_artifact_inventory(base_path, external_backup_path=ext_backup)
            if ext_backup is not None
            else verify_core_artifact_inventory(base_path)
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 2

    if args.block_a_inventory:
        target_out = args.out or "results/extended/logs/block_a_artifact_inventory.json"
        out_path = resolve_safe_extension_path(target_out, "results/extended")
        inv = (
            build_block_a_artifact_inventory(external_backup_path=ext_backup)
            if ext_backup is not None
            else build_block_a_artifact_inventory()
        )
        write_json_atomic(out_path, inv)
        print(json.dumps({"status": "WROTE", "out": str(out_path), "block_a_file_count": inv["block_a_file_count"], "external_backup": inv["external_backup"]}, indent=2))
        return 0

    if args.verify_block_a_inventory:
        base_rel = args.baseline if args.baseline != "results/extended/logs/core_inventory_baseline.json" else "results/extended/logs/block_a_artifact_inventory.json"
        base_path = resolve_safe_extension_path(base_rel, "results/extended")
        res = (
            verify_block_a_artifact_inventory(base_path, external_backup_path=ext_backup)
            if ext_backup is not None
            else verify_block_a_artifact_inventory(base_path)
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 2

    if args.block_e4_inventory:
        target_out = args.out or "results/extended/logs/block_e4_artifact_inventory.json"
        out_path = resolve_safe_extension_path(target_out, "results/extended")
        inv = (
            build_block_e4_artifact_inventory(external_backup_path=ext_backup)
            if ext_backup is not None
            else build_block_e4_artifact_inventory()
        )
        write_json_atomic(out_path, inv)
        print(json.dumps({"status": "WROTE", "out": str(out_path), "block_e4_file_count": inv["block_e4_file_count"], "external_backup": inv["external_backup"]}, indent=2))
        return 0

    if args.verify_block_e4_inventory:
        base_rel = args.baseline if args.baseline != "results/extended/logs/core_inventory_baseline.json" else "results/extended/logs/block_e4_artifact_inventory.json"
        base_path = resolve_safe_extension_path(base_rel, "results/extended")
        res = (
            verify_block_e4_artifact_inventory(base_path, external_backup_path=ext_backup)
            if ext_backup is not None
            else verify_block_e4_artifact_inventory(base_path)
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 2

    if args.block_e3_inventory:
        target_out = args.out or "results/extended/logs/block_e3_artifact_inventory.json"
        out_path = resolve_safe_extension_path(target_out, "results/extended")
        inv = (
            build_block_e3_artifact_inventory(external_backup_path=ext_backup)
            if ext_backup is not None
            else build_block_e3_artifact_inventory()
        )
        write_json_atomic(out_path, inv)
        print(json.dumps({"status": "WROTE", "out": str(out_path), "block_e3_file_count": inv["block_e3_file_count"], "external_backup": inv["external_backup"]}, indent=2))
        return 0

    if args.verify_block_e3_inventory:
        base_rel = args.baseline if args.baseline != "results/extended/logs/core_inventory_baseline.json" else "results/extended/logs/block_e3_artifact_inventory.json"
        base_path = resolve_safe_extension_path(base_rel, "results/extended")
        res = (
            verify_block_e3_artifact_inventory(base_path, external_backup_path=ext_backup)
            if ext_backup is not None
            else verify_block_e3_artifact_inventory(base_path)
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 2

    if not args.block:
        parser.error("--block {a,e3,e4} is required for this mode.")

    cfg_path = Path(args.config) if args.config else Path(f"configs/extension_{args.block}.yaml")
    cfg = load_extension_config(cfg_path)
    if cfg["study_block"] != args.block:
        print(f"ERROR: Config study_block={cfg['study_block']!r} != --block {args.block!r}.", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(summarize_extension_block_matrix(cfg), indent=2, ensure_ascii=False))
        return 0

    if args.audit_sources:
        if args.block == "e4":
            target_out = args.out or f"{cfg['paths']['manifests_dir']}/core_source_equivalence_audit.json"
            out_path = resolve_safe_extension_path(target_out, str(cfg["paths"]["output_root"]))
            audit = audit_e4_core_sources(cfg=cfg, verify_actual_dataset_snapshots=True, output_audit_path=out_path)
            compact_audit = {k: v for k, v in audit.items() if k != "rf_rankings"}
            compact_audit["rf_ranking_ids"] = {k: v["source_ranking_id"] for k, v in audit["rf_rankings"].items()}
            compact_audit["audit_manifest_path"] = str(out_path)
            print(json.dumps(compact_audit, indent=2, ensure_ascii=False))
            return 0 if audit["status"] == "PASS" else 2
        if args.block == "e3":
            out_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], str(cfg["paths"]["output_root"]))
            can_write = not bool(cfg.get("frozen", False))
            audit = audit_e3_core_10k_sources(
                cfg=cfg,
                include_test_noise_check=False,
                output_dir=out_dir,
                allow_write_manifests=can_write,
                verify_actual_dataset_snapshots=True,
            )
            compact_e3 = {
                k: v
                for k, v in audit.items()
                if k not in ("unique_10k_records", "alias_10k_records")
            }
            compact_e3["audit_manifest_path"] = str(out_dir / "core_10k_source_equivalence_audit.json")
            compact_e3["audit_manifests_written"] = can_write
            print(json.dumps(compact_e3, indent=2, ensure_ascii=False))
            return 0 if audit["status"] == "PASS" else 2
        print(f"ERROR: --audit-sources is scoped to blocks e3/e4, got {args.block!r}.", file=sys.stderr)
        return 2

    if args.preview_freeze_proposal:
        if args.block == "e4":
            try:
                out_p = build_proposed_freeze_e4_preview(cfg=cfg, out_path=args.out)
                print(json.dumps({"status": "WROTE_PROPOSAL_PREVIEW", "out": str(out_p), "frozen": cfg["frozen"]}, indent=2))
                return 0
            except Exception as exc:
                print(f"ERROR: Proposed freeze preview failed: {exc}", file=sys.stderr)
                return 2
        if args.block == "e3":
            try:
                out_p = build_proposed_freeze_e3_preview(cfg=cfg, out_path=args.out)
                print(json.dumps({"status": "WROTE_PROPOSAL_PREVIEW", "out": str(out_p), "frozen": cfg["frozen"]}, indent=2))
                return 0
            except Exception as exc:
                print(f"ERROR: Proposed E3 freeze preview failed: {exc}", file=sys.stderr)
                return 2
        print(f"ERROR: --preview-freeze-proposal is only implemented for blocks e3/e4, got {args.block!r}.", file=sys.stderr)
        return 2

    if args.benchmark:
        if args.block != "e3":
            print(f"ERROR: --benchmark is scoped to block 'e3', got {args.block!r}.", file=sys.stderr)
            return 2
        try:
            bench = run_block_e3_benchmark(cfg=cfg, device=str(args.device))
            print(json.dumps(bench, indent=2, ensure_ascii=False))
            return 0
        except Exception as exc:
            print(f"ERROR: Block E3 benchmark failed: {exc}", file=sys.stderr)
            return 2

    if args.preflight:
        if not args.dataset:
            parser.error("--preflight requires --dataset <name>.")
        run_extension_preflight(args.dataset, cfg)
        return 0

    if args.tune:
        if args.block != "a":
            print(f"ERROR: --tune is only defined for block 'a', got {args.block!r}.", file=sys.stderr)
            return 2
        if not args.dataset:
            parser.error("--tune requires --dataset <name>.")
        run_block_a_tuning(args.dataset, str(args.device), cfg, resume=bool(args.resume))
        return 0

    if args.pilot:
        if args.block == "a":
            if not args.dataset or args.seed is None:
                parser.error("--pilot requires --dataset <name> and --seed <int>.")
            run_block_a_pilot(args.dataset, int(args.seed), str(args.device), cfg)
            return 0
        if args.block == "e4":
            smoke_ds = args.dataset or "pol"
            smoke_seed = int(args.seed if args.seed is not None else 42)
            out = run_block_e4_smoke(cfg=cfg, dataset_name=smoke_ds, repeat_seed=smoke_seed, device=str(args.device))
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        print(f"ERROR: --pilot for block {args.block!r} is not authorized.", file=sys.stderr)
        return 2

    if args.generate_freeze_manifest:
        try:
            env_meta = collect_environment_metadata(
                device=str(args.device),
                cpu_threads=int(cfg["execution"]["cpu_threads"]),
            )
            approved_envs = list(cfg["execution"].get("approved_environments", [])) or [env_meta["environment_id"]]
            if args.block == "a":
                scope = build_block_a_freeze_scope(cfg)
                deps = collect_block_a_dependency_fingerprints(cfg)
                default_out = f"{cfg['paths']['manifests_dir']}/freeze_manifest_a.json"
            elif args.block == "e3":
                deps = collect_block_e3_dependency_fingerprints(cfg)
                scope = build_block_e3_freeze_scope(cfg, subset_counts_by_dataset=deps["subset_counts"])
                default_out = f"{cfg['paths']['manifests_dir']}/freeze_manifest_e3.json"
            else:
                deps = collect_block_e4_dependency_fingerprints(cfg)
                scope = build_block_e4_freeze_scope(cfg, d0_map=deps["n_features"])
                default_out = f"{cfg['paths']['manifests_dir']}/freeze_manifest_e4.json"
            manifest = generate_extension_freeze_manifest(
                cfg=cfg,
                approved_environments=approved_envs,
                decisions_approval_ref=str(args.decisions_ref),
                approved_by_human=str(args.approved_by),
                dependency_fingerprints=deps,
                scope_payload=scope,
            )
            target_out = args.out or default_out
            out_path = resolve_safe_extension_path(target_out, str(cfg["paths"]["output_root"]))
            write_json_atomic(out_path, manifest)
            print(json.dumps({"status": "WROTE_FREEZE_MANIFEST", "out": str(out_path), "config_id": manifest["config_id"]}, indent=2))
            return 0
        except Exception as exc:
            print(f"ERROR: Block {args.block.upper()} freeze manifest generation blocked: {exc}", file=sys.stderr)
            return 2

    if args.final:
        if not args.freeze_manifest:
            print("ERROR: --final requires --freeze-manifest <path> (fail-closed).", file=sys.stderr)
            return 2
        parsed_seeds: list[int] | None = None
        if args.seeds is not None:
            parsed_seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
        try:
            final_kwargs: dict[str, Any] = {
                "cfg": cfg,
                "freeze_manifest_path": Path(args.freeze_manifest),
                "device": str(args.device),
                "dataset": args.dataset,
                "seed": args.seed,
                "seeds": parsed_seeds,
                "run_all": bool(args.all),
                "resume": bool(args.resume),
                "validation_mode": "live",
                "batch_id": str(args.batch_id) or None,
                "batch_auth_ref": str(args.batch_auth_ref) or None,
            }
            if args.block == "a":
                batch_out = run_block_a_final(**final_kwargs)
            elif args.block == "e3":
                final_kwargs["size"] = args.size
                batch_out = run_block_e3_final(**final_kwargs)
            else:
                batch_out = run_block_e4_final(**final_kwargs)
            print(json.dumps(batch_out["summary"], indent=2, ensure_ascii=False))
            if not batch_out["batch_complete"]:
                print(
                    f"ERROR: Block {args.block.upper()} final batch incomplete: failed_or_incomplete_cells={batch_out['summary']['failed_or_incomplete_cells']}.",
                    file=sys.stderr,
                )
                return 1
            return 0
        except Exception as exc:
            print(f"ERROR: Block {args.block.upper()} final evaluation blocked: {exc}", file=sys.stderr)
            return 2

    print(
        f"ERROR: Requested mode for block {args.block!r} is not authorized in current phase.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
