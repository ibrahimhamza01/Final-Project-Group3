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
import csv
import hashlib
import io
import json
import signal
import shutil
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code/src"))

from wildquest.evaluation.final_reporting import (  # noqa: E402
    compute_split_report, load_failures, load_records, write_split_reports,
)
from wildquest.evaluation.final_runner import (  # noqa: E402
    DEFAULT_CONFIG_PATH, FAILURE_FIELDS, HELD_OUT_SPLITS, MANIFEST_SPLITS, PIPELINE_FIELDS,
    SPLIT_LABELS, SYNTHETIC_SPLIT, V2_MODES, FinalEvaluationConfig, FinalEvaluationError, HeldOutAccessError,
    ImageIntegrityError, Sample, authorize_split, build_metadata, checked_output_path,
    create_run_directory, load_class_mapping, load_split_samples, prediction_output, read_verified_manifest,
    sha256_file, synthetic_predictions, verified_image_bytes, verify_frozen_protocol, verify_images,
    write_json, write_prediction_files, write_run_state,
)
from wildquest.evaluation.predictions import MAPPING_PATH  # noqa: E402
from wildquest.evaluation.reporting import write_csv  # noqa: E402

OVERRIDABLE = ("checkpoint", "manifest", "class_mapping", "run_id", "output_root", "batch_size",
               "num_workers", "device", "review_threshold")
NO_PREDICTIONS = 3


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
    parser.add_argument("--mode", choices=("classifier", "pipeline", *V2_MODES), default=None,
                        help="legacy mode or production V2 mode (use the corresponding V2 config)")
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
    if done % 25 and done != total:
        return
    print(f"\r{done:,}/{total:,} images", end="" if done < total else "\n",
          file=sys.stderr, flush=True)


def run(args) -> Path:
    for path in (args.config, args.from_predictions, args.failures, args.training_history):
        _check_auxiliary_input(path)
    config_bytes = args.config.read_bytes()
    config = FinalEvaluationConfig.from_dict(json.loads(config_bytes))
    configured_mode = config.mode
    overrides = {name: getattr(args, name) for name in (*OVERRIDABLE, "mode")
                 if getattr(args, name) is not None}
    config = config.with_overrides(**overrides)
    split = args.split
    origin = "synthetic" if args.synthetic_demo else "imported" if args.from_predictions else "dataset"
    report_only = origin != "dataset"
    v2 = config.mode in V2_MODES

    # Reject missing confirmation, an unfrozen protocol or CLI changes before loading any artifacts.
    if split in HELD_OUT_SPLITS and not report_only:
        authorize_split(split, config, confirmation=args.confirm_held_out,
                        checkpoint_sha256=config.checkpoint_sha256, cli_overrides=overrides)
        if args.limit is not None:
            raise HeldOutAccessError("--limit is not allowed for held-out evaluation")
        if v2 and ("output_root" in overrides or config.output_root != "outputs/final_evaluation"):
            raise HeldOutAccessError("Formal V2 runs use the canonical output root and unique run IDs")
    if v2 and (args.from_predictions or configured_mode != config.mode
               or set(overrides) - {"mode", "run_id", "output_root"}):
        raise FinalEvaluationError("V2 uses its versioned configuration and complete evidence export")
    if v2 and not report_only:
        from wildquest.evaluation.final_v2 import load_production_settings

        load_production_settings(config)
    if args.limit is not None and (args.limit < 1 or report_only):
        raise FinalEvaluationError("--limit requires a positive validation subset size")
    checkpoint_path = config.resolve(config.checkpoint) if not report_only else None
    if checkpoint_path is not None:
        for path in (checkpoint_path, config.resolve(config.manifest), config.resolve(config.class_mapping)):
            _check_auxiliary_input(path)
    checkpoint_sha = sha256_file(checkpoint_path) if checkpoint_path else None
    authorization = authorize_split(split, config, confirmation=args.confirm_held_out,
                                    checkpoint_sha256=checkpoint_sha, cli_overrides=overrides,
                                    report_only=report_only)
    if args.synthetic_demo and config.mode != "classifier" and not v2:
        raise FinalEvaluationError("The synthetic demo generates standalone classifier predictions")
    if args.from_predictions:
        imported = load_records(args.from_predictions, expected_split=split)
        load_failures(args.failures, expected_split=split,
                      successful_ids=(r["sample_id"] for r in imported))

    output_root = checked_output_path(config.resolve(config.output_root), root=ROOT)
    run_dir = create_run_directory(output_root, authorization.run_id, split)
    write_run_state(run_dir, "running")
    (run_dir / "RUN_INCOMPLETE.txt").write_text("Evaluation has no terminal status yet.\n")
    print(f"{SPLIT_LABELS[split]} evaluation -> {run_dir}", file=sys.stderr)
    source = "manifest"
    if args.from_predictions:
        source = str(args.from_predictions.resolve())
    elif args.synthetic_demo:
        source = "synthetic_v2()" if v2 else "synthetic_predictions()"
    context = {
        "authorization": authorization, "config": config,
        "mode": config.mode,
        "counts": {"selected": None, "attempted": 0, "evaluated": 0, "failed": 0},
        "checkpoint_path": checkpoint_path, "checkpoint_sha256": checkpoint_sha,
        "predictions_source": source,
        "config_file_sha256": hashlib.sha256(config_bytes).hexdigest(),
    }
    try:
        _evaluate(args, origin, run_dir, context)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        reason = str(exc) or type(exc).__name__
        marker = "RUN_INTERRUPTED.txt" if status == "interrupted" else "RUN_FAILED.txt"
        (run_dir / marker).write_text(traceback.format_exc(), encoding="utf-8")
        if origin == "dataset" and not (run_dir / "integrity_report.json").exists():
            write_json(run_dir / "integrity_report.json", {
                "status": "incomplete", "error": reason, "counts": context["counts"],
                "manifest_sha256": context.get("manifest_sha256"),
                "class_mapping_sha256": context.get("mapping_sha256"),
                "checkpoint_sha256": checkpoint_sha,
            })
        elif isinstance(exc, ImageIntegrityError):
            write_json(run_dir / "runtime_integrity_failure.json", {"status": "failed", "error": reason})
        if not (run_dir / "summary.json").exists():
            write_json(run_dir / "summary.json", {
                "status": status, "reason": reason, "split": split, "mode": context["mode"],
                "origin": origin, "counts": context["counts"],
            })
        _finish(run_dir, origin, context, status, reason)
        raise
    return run_dir


def _check_auxiliary_input(path):
    if path is None:
        return
    resolved = Path(path).resolve()
    images = ROOT / "data/raw/images"
    if any(resolved.is_relative_to(images / split) for split in HELD_OUT_SPLITS):
        raise HeldOutAccessError("Auxiliary inputs cannot point to held-out image files")


def _finish(run_dir, origin, context, status, reason=None):
    outputs = sorted({p.name for p in run_dir.iterdir() if p.name != "RUN_INCOMPLETE.txt"} |
                     {"run_status.json", "evaluation_metadata.json"})
    metadata = build_metadata(**context)
    population = {
        "dataset": ("unverified_dataset_input" if context["counts"]["selected"] is None
                    else "verified_manifest_selection"),
        "synthetic": "generated_fixture", "imported": "supplied_outcomes_only",
    }
    metadata.update(origin=origin, status=status, outputs=outputs,
                    formal_result=(status == "completed" and origin == "dataset"
                                   and context["authorization"].held_out
                                   and context["authorization"].protocol_verified),
                    population_provenance=population[origin])
    if context["mode"] in V2_MODES and status == "completed":
        metadata["artifact_sha256"] = {
            name: sha256_file(run_dir / name) for name in outputs
            if name not in {"run_status.json", "evaluation_metadata.json"}
        }
    path = run_dir / "evaluation_metadata.json"
    if status == "completed" or not path.exists():
        write_json(path, metadata)
    write_run_state(run_dir, status, reason=reason, outputs=outputs)
    (run_dir / "RUN_INCOMPLETE.txt").unlink(missing_ok=True)


def _write_inventory(run_dir, samples):
    write_csv(run_dir / "selected_samples.csv", Sample.__dataclass_fields__, map(asdict, samples))


def _outcome_inventory(run_dir, split, failures):
    records = load_records(run_dir / "predictions.csv", expected_split=split)

    def sample(row, class_id):
        return Sample(row["sample_id"], split, row["local_path"], class_id, **{
            k: row.get(k, "") for k in ("photo_id", "observer_id", "license", "observation_uuid",
                                       "photo_url", "source_snapshot")})
    return ([sample(r, r["true"]) for r in records]
            + [sample(f, f["true_class_id"]) for f in failures])


def _evaluate(args, origin, run_dir, context):
    config, authorization = context["config"], context["authorization"]
    split, mode = authorization.split, context["mode"]
    pipeline_records = example_image = None
    if mode in V2_MODES:
        samples = _evaluate_v2(args, origin, run_dir, context)
    elif origin == "synthetic":
        rows, failures = synthetic_predictions(seed=config.seed)
        write_prediction_files(run_dir, rows, failures, split)
    elif origin == "imported":
        shutil.copyfile(args.from_predictions, run_dir / "predictions.csv")
        if args.failures:
            shutil.copyfile(args.failures, run_dir / "failed_samples.csv")
        else:
            write_csv(run_dir / "failed_samples.csv", FAILURE_FIELDS, ())
    else:
        from wildquest.evaluation.final_runner import (
            build_megadetector, check_checkpoint_metadata, inspect_megadetector, load_classifier,
            resolve_device, run_classifier, run_pipeline, scientific_protocol,
        )

        manifest_path = config.resolve(config.manifest)
        context["manifest_path"] = manifest_path
        verified_manifest = read_verified_manifest(manifest_path)
        context["manifest_sha256"] = manifest_sha = verified_manifest[1]
        samples = load_split_samples(manifest_path, split, authorization, limit=args.limit,
                                     verified_manifest=verified_manifest)
        _write_inventory(run_dir, samples)
        context["counts"]["selected"] = len(samples)
        mapping_path = config.resolve(config.class_mapping)
        mapping_sha = sha256_file(mapping_path)
        mapping = load_class_mapping(mapping_path)
        context.update(mapping=mapping, mapping_sha256=mapping_sha)
        if authorization.held_out and mapping_sha != sha256_file(MAPPING_PATH):
            raise HeldOutAccessError("Formal evaluation requires the canonical frozen class mapping hash")
        device = resolve_device(config.device)
        if mode == "classifier":
            model, training = load_classifier(context["checkpoint_path"], mapping, manifest_sha, device)
            detector_info = None
        else:
            import torch
            from wildquest.inference import EfficientNetClassifier, InferencePipeline

            checkpoint = torch.load(context["checkpoint_path"], map_location="cpu", weights_only=True)
            training = check_checkpoint_metadata(checkpoint, mapping, manifest_sha)
            del checkpoint
            _check_auxiliary_input(config.pipeline.detector_bundle)
            detector_info = inspect_megadetector(config.pipeline)
        protocol = scientific_protocol(config, context["checkpoint_sha256"], manifest_sha,
                                       mapping_sha, device, detector_info)
        context.update(training_metadata=training, device=device, detector=detector_info, protocol=protocol)
        authorization = verify_frozen_protocol(authorization, config, protocol)
        context["authorization"] = authorization
        if mode == "pipeline":
            classifier = EfficientNetClassifier(context["checkpoint_path"], device=device)
            detector = build_megadetector(config.pipeline, detector_info)
        if sha256_file(context["checkpoint_path"]) != context["checkpoint_sha256"]:
            raise FinalEvaluationError("Classifier checkpoint changed during model loading")
        integrity = verify_images(samples, ROOT, authorization)
        integrity.update(manifest_sha256=manifest_sha, class_mapping_sha256=mapping_sha,
                         checkpoint_sha256=context["checkpoint_sha256"], split=split)
        write_json(run_dir / "integrity_report.json", integrity)
        if integrity["failures"]:
            raise FinalEvaluationError(f"{len(integrity['failures'])} selected images failed integrity "
                                       f"verification. See {run_dir / 'integrity_report.json'}")
        kwargs = {"root": ROOT, "authorization": authorization, "progress": _progress}
        if mode == "classifier":
            with prediction_output(run_dir) as append:
                run_classifier(samples, model, device, batch_size=config.batch_size,
                               num_workers=config.num_workers, seed=config.seed,
                               on_batch=_record_batch(append, context["counts"]), **kwargs)
        else:
            with prediction_output(run_dir, PIPELINE_FIELDS, include_pipeline=True) as append:
                record_batch = _record_batch(append, context["counts"])

                def record_outcome(row):
                    rows = [row] if row["status"] == "ok" else []
                    failures = [] if rows else [{k: row[k] for k in FAILURE_FIELDS}]
                    record_batch(rows, failures, [row])

                pipeline_records = run_pipeline(samples, InferencePipeline(detector, classifier),
                                                on_outcome=record_outcome, **kwargs)

        if not args.no_figures:
            from PIL import Image

            selected = {s.sample_id: s for s in samples}

            def example_image(sample_id):
                contents = verified_image_bytes(ROOT, selected[sample_id], authorization)
                with Image.open(io.BytesIO(contents)) as image:
                    if mode == "pipeline":
                        from wildquest.detection import prepare_image
                        return prepare_image(image)
                    return image.convert("RGB")

    failures = load_failures(run_dir / "failed_samples.csv", expected_split=split)
    if origin != "dataset" and mode not in V2_MODES:
        samples = _outcome_inventory(run_dir, split, failures)
        _write_inventory(run_dir, samples)
    report = compute_split_report(
        run_dir / "predictions.csv", split=split, failures=failures, mode=mode, inventory=samples,
        review_threshold=config.review_threshold, high_confidence=config.high_confidence,
        bootstrap_resamples=0 if mode in V2_MODES else config.bootstrap_resamples, seed=config.seed,
        pipeline_records=pipeline_records, origin=origin)
    if mode in V2_MODES:
        from wildquest.evaluation.final_v2_reporting import add_v2_report

        add_v2_report(run_dir, report, samples, config, figures=not args.no_figures)
    counts = report["summary"]["counts"]
    counts["selected"] = len(samples)
    context["counts"] = counts
    status = report["summary"]["status"]
    write_split_reports(run_dir, report, figures=not args.no_figures,
                        examples_per_figure=config.examples_per_figure, example_image=example_image,
                        training_history=args.training_history)
    reason = None
    if status == "failed":
        reason = "Every attempted image lacks a successful prediction. See failed_samples.csv."
        (run_dir / "RUN_FAILED.txt").write_text(reason + "\n", encoding="utf-8")
    elif status == "completed_without_predictions":
        reason = "The detector returned no qualifying detections on every attempted image."
    _finish(run_dir, origin, context, status, reason)
    _print_summary(report["summary"], run_dir)


def _evaluate_v2(args, origin, run_dir, context):
    from wildquest.evaluation.final_runner import resolve_device
    from wildquest.evaluation.final_v2 import run_v2_dataset

    config, authorization = context["config"], context["authorization"]
    if origin == "synthetic":
        from wildquest.evaluation.final_v2_fixtures import synthetic_v2

        samples, pipeline, read_image = synthetic_v2(config)
        _write_inventory(run_dir, samples)
        context["counts"]["selected"] = len(samples)
        from wildquest.evaluation.final_v2 import write_attempts

        write_attempts(run_dir, samples, pipeline, V2_MODES[config.mode], read_image, context["counts"])
        return samples

    manifest_path = config.resolve(config.manifest)
    verified_manifest = read_verified_manifest(manifest_path)
    samples = load_split_samples(manifest_path, authorization.split, authorization, limit=args.limit,
                                 verified_manifest=verified_manifest)
    samples.sort(key=lambda sample: (sample.true_class_id, sample.photo_id))
    if authorization.split == "val" and args.limit is None and len(samples) != 2500:
        raise FinalEvaluationError("Full validation requires exactly 2,500 samples")
    _write_inventory(run_dir, samples)
    context["counts"]["selected"] = len(samples)
    mapping_path = config.resolve(config.class_mapping)
    context.update(manifest_path=manifest_path, manifest_sha256=verified_manifest[1],
                   mapping=load_class_mapping(mapping_path), mapping_sha256=sha256_file(mapping_path))
    run_v2_dataset(config, run_dir, context, samples, resolve_device(config.device), _progress)
    return samples


def _record_batch(append, counts):
    def record(rows, failures, pipeline_rows=()):
        append(rows, failures, pipeline_rows)
        counts["attempted"] += len(rows) + len(failures)
        counts["evaluated"] += len(rows)
        counts["failed"] += len(failures)

    return record

def _print_summary(summary, run_dir):
    m, c = summary["metrics"], summary["counts"]
    print(f"{summary['split_label']} ({summary['mode']}, {summary['origin']}, {summary['status']}) "
          f"attempted {c['attempted']:,}, evaluated {c['evaluated']:,}, unavailable {c['failed']:,}")

    def score(value):
        return "n/a" if value is None else f"{value:.4f}"
    print(f"Conditional Top-1 {score(m['conditional_top1_accuracy'])} | "
          f"Conditional Top-3 {score(m['conditional_top3_accuracy'])} | "
          f"Conditional macro F1 {score(m['conditional_macro_f1'])} | "
          f"All-attempt Top-1 {score(m['all_attempt_top1_recognition_accuracy'])}")
    print(f"Wrote reports to {run_dir}")


def _interrupt(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main(argv=None):
    args = parse_args(argv)
    try:
        run_dir = run(args)
    except KeyboardInterrupt:
        print("Evaluation interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    status = json.loads((run_dir / "run_status.json").read_text())["status"]
    return 0 if status == "completed" else NO_PREDICTIONS


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt)
    sys.exit(main())
