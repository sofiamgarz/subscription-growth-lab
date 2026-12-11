"""Command-line interface for subscription-growth-lab."""

from __future__ import annotations

import argparse
from pathlib import Path

from growthlab.report import format_terminal_report, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="growthlab",
        description="Consumer subscription cohort economics and experimentation lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="Run all studies, write JSON summary, and render SVG figures.")
    run_cmd.add_argument("--results-dir", type=Path, default=Path("results"))
    run_cmd.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    run_cmd.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        summary = run_pipeline(args.results_dir, args.figures_dir, seed=args.seed)
        print(format_terminal_report(summary))
        return 0
    return 1
