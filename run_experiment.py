"""CLI entrypoint for experiment preflight, pilot, tuning, and final evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from src.config import load_config


def build_parser() -> argparse.ArgumentParser:
    """Create the safe CLI parser with mutually exclusive execution modes."""
    parser = argparse.ArgumentParser(
        description="Controlled evaluation of RF-based feature selection for MLP robustness."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--preflight", action="store_true", help="Fetch & inspect dataset schema/duplicates only.")
    mode_group.add_argument("--pilot", action="store_true", help="Run validation-only Day-1 vertical slice pilot (M4).")
    mode_group.add_argument("--tune", action="store_true", help="Run clean validation-only hyperparameter tuning (M5).")
    mode_group.add_argument("--final", action="store_true", help="Run authorized final evaluation after freeze (M5+).")
    mode_group.add_argument("--dry-run", action="store_true", help="Print expected matrix and fit counts without running (M5).")

    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to YAML config (relative to repo root).")
    parser.add_argument("--dataset", default=None, help="Target dataset name (e.g., pol, MiniBooNE, jannis).")
    parser.add_argument("--seed", type=int, default=None, help="Repeat seed (e.g., 42, 21, 84).")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="Compute device.")
    parser.add_argument("--tier", default="tier3", choices=("tier1", "tier2", "tier3"), help="Target evaluation tier.")
    parser.add_argument("--freeze-manifest", default=None, help="Path to post-commit freeze manifest JSON (required for --final).")
    parser.add_argument("--all", action="store_true", help="Run all datasets/seeds approved in freeze manifest.")
    parser.add_argument("--resume", action="store_true", help="Skip already completed valid runs.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI commands with fail-closed guards for final evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))

    if args.final:
        print(
            "ERROR: --final is blocked in M0-M1. A committed frozen config, approved DECISIONS.md, "
            "and post-commit freeze manifest (M5+) plus explicit human authorization are required.",
            file=sys.stderr,
        )
        return 2

    if args.preflight:
        if not args.dataset:
            parser.error("--preflight requires --dataset <name>.")
        from src.data import run_preflight

        run_preflight(args.dataset, cfg)
        return 0

    if args.pilot or args.tune or args.dry_run:
        print(
            "ERROR: --pilot (M4) and --tune / --dry-run (M5) are not yet implemented in the M0-M1 scope.",
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
