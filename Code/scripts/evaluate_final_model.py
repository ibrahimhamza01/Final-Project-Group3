#!/usr/bin/env python3
"""Final WildQuest model evaluation (issue #21).

Development (no confirmation needed):
  python Code/scripts/evaluate_final_model.py --split val
  python Code/scripts/evaluate_final_model.py --synthetic-demo

Formal held-out run (only after the model and Code/configs/final_evaluation.json are frozen):
  python Code/scripts/evaluate_final_model.py --split test --confirm-held-out test
  python Code/scripts/evaluate_final_model.py --split dmv_test --confirm-held-out dmv_test

Re-score an existing predictions.csv without a model:
  python Code/scripts/evaluate_final_model.py --split val --from-predictions preds.csv

Results go to <output_root>/<run_id>/<split>/ and are never overwritten.
Formal results must not be used for tuning, retraining, or threshold selection.
"""

import argparse
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code/src"))

from wildquest.evaluation.final_reporting import (  # noqa: E402
    compute_split_report, load_failures, load_records, write_split_reports,
)
from wildquest.evaluation.final_runner import (  # noqa: E402
    DEFAULT_CONFIG_PATH, FAILURE_FIELDS, MANIFEST_SPLITS, PIPELINE_FIELDS,
    SPLIT_LABELS, SYNTHETIC_SPLIT, FinalEvaluationConfig, FinalEvaluationError,
    HeldOutAccessError, authorize_split, build_metadata, create_run_directory,
    load_class_mapping, load_split_samples, sha256_file, synthetic_predictions,
    verify_manifest, write_json, write_prediction_files,
)

# CLI option -> config field. Frozen fields are refused for held-out runs.
OVERRIDABLE = ("checkpoint", "manifest", "class_mapping", "run_id", "output_root", "batch_size",
               "num_workers", "device", "review_threshold")


def _fraction(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("expected a number between 0 and 1")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=MANIFEST_SPLITS + (SYNTHETIC_SPLIT,), default="val",
                        help="dataset split (default: val; held-out splits need confirmation)")
    parser.add_argument("--confirm-held-out", metavar="SPLIT",
                        help="required for test/dmv_test; must repeat the split name")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--mode", choices=("classifier", "pipeline"), default="classifier",
                        help="standalone classifier (default) or detector + crop classifier")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-predictions", type=Path, metavar="CSV",
                        help="score an existing predictions.csv instead of running a model")
    source.add_argument("--synthetic-demo", action="store_true",
                        help="score generated predictions (split 'synthetic'); no data needed")
    parser.add_argument("--failures", type=Path, help="failed_samples.csv for --from-predictions")
    parser.add_argument("--training-history", type=Path,
                        help="history.csv from train_classifier.py for training curves")
    parser.add_argument("--limit", type=int, help="development only: first N samples of the split")
    parser.add_argument("--no-figures", action="store_true", help="skip matplotlib figures")
    for name in OVERRIDABLE:
        kind = (int if name in ("batch_size", "num_workers") else
                _fraction if name == "review_threshold" else str)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=None)
    args = parser.parse_args(argv)
    if args.synthetic_demo:
        if args.split not in ("val", SYNTHETIC_SPLIT):
            parser.error("--synthetic-demo always uses the 'synthetic' split")
        args.split = SYNTHETIC_SPLIT
    if args.split == SYNTHETIC_SPLIT and not (args.synthetic_demo or args.from_predictions):
        parser.error("split 'synthetic' is only for --synthetic-demo or --from-predictions")
    if args.failures and not args.from_predictions:
        parser.error("--failures is only used with --from-predictions")
    return args


def _progress(done, total):
    print(f"\r{done:,}/{total:,} images", end="" if done < total else "\n",
          file=sys.stderr, flush=True)


def run(args) -> Path:
    config = FinalEvaluationConfig.load(args.config)
    overrides = {name: getattr(args, name) for name in OVERRIDABLE if getattr(args, name) is not None}
    config = config.with_overrides(**overrides)
    report_only = bool(args.from_predictions or args.synthetic_demo)
    split = args.split

    checkpoint_path = config.resolve(config.checkpoint)
    checkpoint_sha = None
    if not report_only:
        if not checkpoint_path.is_file():
            raise FinalEvaluationError(f"Checkpoint not found: {checkpoint_path}")
        checkpoint_sha = sha256_file(checkpoint_path)
    authorization = authorize_split(split, config, confirmation=args.confirm_held_out,
                                    checkpoint_sha256=checkpoint_sha,
                                    cli_overrides=overrides.keys(), report_only=report_only)
    if args.limit is not None and authorization.held_out:
        raise HeldOutAccessError("--limit is not allowed for held-out evaluation")
    if args.from_predictions:
        # Validate before creating the run directory so a bad file leaves nothing behind.
        load_records(args.from_predictions, expected_split=split)
        load_failures(args.failures, expected_split=split)

    run_dir = create_run_directory(config.resolve(config.output_root), authorization.run_id, split)
    print(f"{SPLIT_LABELS[split]} evaluation -> {run_dir}", file=sys.stderr)
    try:
        return _evaluate(args, config, authorization, run_dir, checkpoint_path, checkpoint_sha)
    except BaseException:
        # Keep partial output for diagnosis, clearly marked; never delete or reuse it.
        (run_dir / "RUN_FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def _evaluate(args, config, authorization, run_dir, checkpoint_path, checkpoint_sha):
    split, mode = authorization.split, args.mode
    manifest_path = config.resolve(config.manifest)
    mapping = training = device = detector_info = manifest_sha = None
    pipeline_records = None
    source = None

    if args.synthetic_demo:
        mode = "classifier"
        rows, failures = synthetic_predictions(seed=config.seed)
        predictions_path, _ = write_prediction_files(run_dir, rows, failures, split)
        source = "synthetic_predictions()"
    elif args.from_predictions:
        predictions_path = run_dir / "predictions.csv"
        shutil.copyfile(args.from_predictions, predictions_path)
        if args.failures:
            shutil.copyfile(args.failures, run_dir / "failed_samples.csv")
        source = str(args.from_predictions.resolve())
    else:
        mapping = load_class_mapping(config.resolve(config.class_mapping))
        manifest_sha = verify_manifest(manifest_path)
        samples = load_split_samples(manifest_path, split, authorization, limit=args.limit)
        if mode == "classifier":
            from wildquest.evaluation.final_runner import (load_classifier, resolve_device,
                                                           run_classifier)
            device = resolve_device(config.device)
            model, training = load_classifier(checkpoint_path, mapping, manifest_sha, device)
            rows, failures = run_classifier(samples, model, device, batch_size=config.batch_size,
                                            num_workers=config.num_workers, seed=config.seed,
                                            progress=_progress)
            predictions_path, _ = write_prediction_files(run_dir, rows, failures, split)
        else:
            predictions_path, training, device, detector_info, pipeline_records = _run_pipeline(
                config, samples, run_dir, split, checkpoint_path, mapping, manifest_sha)
        source = "manifest"

    failures = load_failures(run_dir / "failed_samples.csv", expected_split=split)
    report = compute_split_report(
        predictions_path, split=split, failures=failures, mode=mode,
        review_threshold=config.review_threshold, high_confidence=config.high_confidence,
        bootstrap_resamples=config.bootstrap_resamples, seed=config.seed,
        pipeline_records=pipeline_records)
    image_root = ROOT if source == "manifest" else None
    files = write_split_reports(run_dir, report, figures=not args.no_figures,
                               examples_per_figure=config.examples_per_figure,
                               image_root=image_root, training_history=args.training_history)
    counts = dict(report["summary"]["counts"])
    metadata = build_metadata(
        authorization=authorization, config=config, mode=mode, counts=counts,
        checkpoint_path=None if source != "manifest" else checkpoint_path,
        checkpoint_sha256=checkpoint_sha, training_metadata=training,
        manifest_path=manifest_path if source == "manifest" else None,
        manifest_sha256=manifest_sha, mapping=mapping, device=device,
        detector=detector_info, predictions_source=source)
    metadata["outputs"] = sorted(files + ["predictions.csv", "evaluation_metadata.json"]
                                 + (["failed_samples.csv"] if (run_dir / "failed_samples.csv").exists() else []))
    write_json(run_dir / "evaluation_metadata.json", metadata)
    _print_summary(report["summary"], run_dir)
    return run_dir


def _run_pipeline(config, samples, run_dir, split, checkpoint_path, mapping, manifest_sha):
    import csv

    import torch

    from wildquest.evaluation.final_runner import (build_megadetector, check_checkpoint_metadata,
                                                   resolve_device, run_pipeline)
    from wildquest.inference import EfficientNetClassifier, InferencePipeline

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    training = check_checkpoint_metadata(checkpoint, mapping, manifest_sha)
    del checkpoint
    device = resolve_device(config.device)
    classifier = EfficientNetClassifier(checkpoint_path, device=device)
    detector, detector_info = build_megadetector(config.pipeline)
    records = run_pipeline(samples, InferencePipeline(detector, classifier), progress=_progress)

    with (run_dir / "pipeline_outcomes.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=PIPELINE_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    ok = [r for r in records if r["status"] == "ok"]
    failures = [{**{k: r[k] for k in ("sample_id", "split", "local_path", "status", "true_class_id")},
                 "error_stage": r["outcome"], "error_type": r["outcome"], "error_message": ""}
                for r in records if r["status"] != "ok"]
    predictions_path, _ = write_prediction_files(run_dir, ok, [
        {k: f[k] for k in FAILURE_FIELDS} for f in failures], split, columns=PIPELINE_FIELDS)
    return predictions_path, training, device, detector_info, records


def _print_summary(summary, run_dir):
    m, c = summary["metrics"], summary["counts"]
    if summary["split"] == SYNTHETIC_SPLIT:
        print("SYNTHETIC FIXTURE: these numbers are not model results.")
    if summary["held_out"]:
        print("HELD-OUT RESULT: do not tune, retrain, or select thresholds with it.")
    print(f"{summary['split_label']} ({summary['mode']}): attempted {c['attempted']:,}, "
          f"evaluated {c['evaluated']:,}, failed {c['failed']:,}")
    top3 = m.get("top3_accuracy")
    print(f"Top-1 accuracy {m['top1_accuracy']:.4f} | Top-3 "
          f"{'n/a' if top3 is None else f'{top3:.4f}'} | Macro F1 {m['macro_f1']:.4f} | "
          f"Weighted F1 {m['weighted_f1']:.4f}")
    print(f"Wrote reports to {run_dir}")


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (FinalEvaluationError, HeldOutAccessError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())


