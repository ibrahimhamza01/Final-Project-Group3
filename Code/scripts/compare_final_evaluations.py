#!/usr/bin/env python3
"""Compare General vs DMV or paired V2 standalone vs adaptive evaluation results.

  python Code/scripts/compare_final_evaluations.py \
    --general outputs/final_evaluation/<run_id>/test \
    --dmv outputs/final_evaluation/<run_id>/dmv_test

Differences are DMV minus General. The two splits are never pooled into one number.
For a matched comparison supply --standalone and --adaptive for the same split.
For development, any two result directories (e.g. two --synthetic-demo runs) can be compared;
the output is then labeled as a development comparison.
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code/src"))

from wildquest.evaluation.final_reporting import compare_runs, write_comparison  # noqa: E402
from wildquest.evaluation.final_runner import (  # noqa: E402
    DEFAULT_CONFIG_PATH, FinalEvaluationConfig, FinalEvaluationError, checked_output_path,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--general", type=Path,
                        help="result directory of the general test split (first)")
    parser.add_argument("--dmv", type=Path,
                        help="result directory of the DMV test split (second)")
    parser.add_argument("--standalone", type=Path, help="V2 standalone result directory (first)")
    parser.add_argument("--adaptive", type=Path, help="V2 adaptive result on the same inventory (second)")
    parser.add_argument("--output-dir", type=Path,
                        help="new directory for the comparison (default: <run>/comparison)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help="read bootstrap_resamples and seed from this config")
    parser.add_argument("--bootstrap-resamples", type=int,
                        help="override development resampling; formal results use the frozen settings")
    parser.add_argument("--allow-different-models", action="store_true",
                        help="allow an experimental comparison between different development protocols")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    if args.bootstrap_resamples is not None and args.bootstrap_resamples < 0:
        parser.error("--bootstrap-resamples must be >= 0")
    regional = args.general and args.dmv and not (args.standalone or args.adaptive)
    paired = args.standalone and args.adaptive and not (args.general or args.dmv)
    if not (regional or paired):
        parser.error("provide either --general and --dmv or --standalone and --adaptive")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        config = FinalEvaluationConfig.load(args.config)
        resamples = (config.bootstrap_resamples if args.bootstrap_resamples is None
                     else args.bootstrap_resamples)
        first, second = (args.standalone, args.adaptive) if args.standalone else (args.general, args.dmv)
        comparison = compare_runs(first, second, paired=bool(args.standalone),
                                  allow_different_models=args.allow_different_models,
                                  bootstrap_resamples=resamples, seed=config.seed)
        output_dir = checked_output_path(
            args.output_dir or first.resolve().parent / "comparison", root=ROOT)
        write_comparison(comparison, output_dir, figures=not args.no_figures)
    except (FinalEvaluationError, OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print({"development_only": "Development-only comparison",
           "experimental_cross_protocol": "Experimental development cross-model or cross-protocol comparison",
           "formal_matched_modes": "Formal paired standalone versus adaptive comparison",
           "development_matched_modes": "Development paired standalone versus adaptive comparison",
           "formal_general_vs_dmv": "Formal General versus DMV comparison"}[comparison["comparison_type"]])
    for note in comparison["observations"]:
        print(f"- {note}")
    print(f"Wrote comparison to {Path(output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
