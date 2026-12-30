"""Command-line entry point for the AI4I machine failure analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

try:  # Supports both `python -m src.main` and direct script execution.
    from .data_analysis import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, run_analysis
except ImportError:  # pragma: no cover - exercised by direct script invocation
    from data_analysis import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, run_analysis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the AI4I machine failure classifiers."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"CSV dataset path (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for generated figures (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display figures after saving them.",
    )
    parser.add_argument(
        "--no-show",
        dest="show_plots",
        action="store_false",
        help="Do not open interactive plot windows (the default).",
    )
    parser.set_defaults(show_plots=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_analysis(
        data_path=args.data_path,
        output_dir=args.output_dir,
        show_plots=args.show_plots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
