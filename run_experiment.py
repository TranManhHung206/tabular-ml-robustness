"""CLI entrypoint for preflight, dry-run matrix, pilot, clean tuning, and guarded final evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from src.config import collect_environment_metadata, generate_freeze_manifest, load_config
from src.data import load_training_bundle_for_dataset, run_preflight
from src.feature_selection import select_rf_features
from src.runner import run_dry_run, run_final, run_pilot as _runner_run_pilot, run_tuning
from src.storage import write_json_atomic


def run_pilot(dataset_name: str, repeat_seed: int, device: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Delegate pilot execution while preserving module-level monkeypatch hooks for tests."""
    return _runner_run_pilot(
        dataset_name=dataset_name,
        repeat_seed=repeat_seed,
        device=device,
        cfg=cfg,
        rf_selector_fn=select_rf_features,
        bundle_loader_fn=load_training_bundle_for_dataset,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the safe CLI parser with mutually exclusive execution modes."""
    parser = argparse.ArgumentParser(
        description="Controlled evaluation of RF-based feature selection for MLP robustness."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--preflight", action="store_true", help="Fetch & inspect dataset schema/duplicates only.")
    mode_group.add_argument("--dry-run", action="store_true", help="Print expected matrix and fit counts without running.")
    mode_group.add_argument("--pilot", action="store_true", help="Run validation-only Day-1 vertical slice pilot.")
    mode_group.add_argument("--tune", action="store_true", help="Run clean validation-only hyperparameter tuning.")
    mode_group.add_argument("--generate-freeze-manifest", action="store_true", help="Generate post-commit freeze manifest (requires frozen=true and clean Git HEAD).")
    mode_group.add_argument("--final", action="store_true", help="Run authorized final evaluation after freeze manifest check.")

    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to YAML config (relative to repo root).")
    parser.add_argument("--dataset", default=None, help="Target dataset name (e.g., pol, MiniBooNE, jannis).")
    parser.add_argument("--seed", type=int, default=None, help="Repeat seed (e.g., 42, 21, 84).")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="Compute device.")
    parser.add_argument("--tier", default="tier3", choices=("tier1", "tier2", "tier3"), help="Target evaluation tier.")
    parser.add_argument("--freeze-manifest", default=None, help="Path to post-commit freeze manifest JSON (required for --final).")
    parser.add_argument("--approved-by", default="", help="Human Technical Lead name for --generate-freeze-manifest.")
    parser.add_argument("--decisions-ref", default="", help="DECISIONS.md reference for --generate-freeze-manifest.")
    parser.add_argument("--out", default="results/manifests/freeze_manifest.json", help="Output path for --generate-freeze-manifest.")
    parser.add_argument("--all", action="store_true", help="Run all datasets/seeds approved in freeze manifest.")
    parser.add_argument("--resume", action="store_true", help="Skip already completed valid runs matching execution_key.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI commands with fail-closed guards for final evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))

    if args.final:
        if not args.freeze_manifest:
            print("ERROR: --final requires --freeze-manifest <path> (fail-closed).", file=sys.stderr)
            return 2
        try:
            run_final(
                cfg=cfg,
                freeze_manifest_path=Path(args.freeze_manifest),
                device=str(args.device),
                dataset=args.dataset,
                seed=args.seed,
                run_all=bool(args.all),
                resume=bool(args.resume),
            )
            return 0
        except Exception as exc:
            print(f"ERROR: Final evaluation blocked: {exc}", file=sys.stderr)
            return 2

    if args.generate_freeze_manifest:
        try:
            env_meta = collect_environment_metadata(
                device=str(args.device),
                cpu_threads=int(cfg["execution"]["cpu_threads"]),
            )
            approved_envs = list(cfg["execution"].get("approved_environments", [])) or [env_meta["environment_id"]]
            manifest = generate_freeze_manifest(
                cfg=cfg,
                approved_tier=str(args.tier),
                approved_datasets=list(cfg["datasets"].keys()),
                approved_seeds=[int(s) for s in cfg["seeds"]["repeat_seeds"]],
                approved_environments=approved_envs,
                decisions_approval_ref=str(args.decisions_ref),
                approved_by_human=str(args.approved_by),
            )
            out_path = Path(args.out)
            write_json_atomic(out_path, manifest)
            print(f"Generated freeze manifest at {out_path}")
            return 0
        except Exception as exc:
            print(f"ERROR: Freeze manifest generation blocked: {exc}", file=sys.stderr)
            return 2

    if args.dry_run:
        run_dry_run(cfg=cfg, tier=str(args.tier), dataset=args.dataset, seed=args.seed)
        return 0

    if args.preflight:
        if not args.dataset:
            parser.error("--preflight requires --dataset <name>.")
        run_preflight(args.dataset, cfg)
        return 0

    if args.pilot:
        if not args.dataset or args.seed is None:
            parser.error("--pilot requires --dataset <name> and --seed <int>.")
        run_pilot(args.dataset, int(args.seed), str(args.device), cfg)
        return 0

    if args.tune:
        if not args.dataset:
            parser.error("--tune requires --dataset <name>.")
        run_tuning(args.dataset, str(args.device), cfg, resume=bool(args.resume))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
