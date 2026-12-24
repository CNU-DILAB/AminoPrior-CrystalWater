"""Compare confidence thresholds using existing WaterFlow caches, without models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .common import ROOT, read_ids, sha256, upstream_path, water_records, write_json, xyz_records

DEFAULT_THRESHOLDS = "0,0.01,0.05,0.10,0.20,0.25,0.30,0.40,0.50,0.60,0.70,0.75,0.80,0.90"


def _worker_setup():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("TRANSFORMERS_CACHE", None)
    os.environ["HF_HOME"] = os.environ.get("WATERFLOW_HF_HOME", str(ROOT / "waterflow/.hf-cache"))
    os.environ["HF_HUB_CACHE"] = os.environ.get("WATERFLOW_HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
    os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ["HF_HUB_CACHE"]
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "waterflow/.mpl-cache"))
    import torch

    torch.set_num_threads(1)
    upstream_path()
    sys.path.insert(0, str(ROOT / "common_metrics"))


def inspect_source(run: Path, splits: list[str]) -> dict:
    report_path = run / "evaluation" / "metrics_summary.json"
    report = json.loads(report_path.read_text())
    if report.get("failures"):
        raise ValueError(f"Source evaluation contains failures: {report_path}")
    settings = report["settings"]
    prepared = Path(report["prepared_dir"])
    if json.loads((prepared / "protocol.json").read_text())["dataset_sha256"] != settings["dataset_sha256"]:
        raise ValueError(f"Prepared dataset no longer matches {run}")
    for key, relative in (("flow_checkpoint", "flow/checkpoints/best.pt"),
                          ("confidence_checkpoint", "confidence/checkpoints/best.pt"),
                          ("flow_config", "flow/config.json"),
                          ("confidence_config", "confidence/config.json")):
        if sha256(run / relative) != settings[key]:
            raise ValueError(f"Source {key} changed since evaluation: {run}")
    if report["proposal_mode"] == "amino_prior":
        config = json.loads((run / "flow/config.json").read_text())
        prior = settings["amino_prior_runtime"]
        for path, key in ((Path(config["amino_model_path"]), "checkpoint_sha256"),
                          (Path(config["amino_model_py"]), "model_definition_sha256"),
                          (ROOT / "waterflow_native/amino_prior.py", "prior_code_sha256")):
            if sha256(path) != prior[key]:
                raise ValueError(f"Frozen prior changed since evaluation: {path}")
    cache_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
    raw_dir = run / "evaluation/raw" / cache_key
    if json.loads((raw_dir / "settings.json").read_text()) != settings:
        raise ValueError(f"Cache settings disagree: {raw_dir}")
    ids, common = {}, {}
    for split in splits:
        ids[split] = read_ids(prepared / "manifests" / f"{split}_all_ids.txt")
        common[split] = set(read_ids(prepared / "manifests" / f"{split}_with_water_ids.txt"))
        if not common[split].issubset(ids[split]):
            raise ValueError(f"Invalid common subset: {split}")
        if not all((raw_dir / f"{sid}_final.pt").is_file() for sid in ids[split]):
            raise FileNotFoundError(f"Missing raw cache in {raw_dir}; cache-only sweep cannot infer replacements")
        for subset, expected in (("all", len(ids[split])), ("common_with_water", len(common[split]))):
            source = report["thresholds"]["0.5"][split][subset]
            if source["completed_samples"] != source["expected_samples"] or source["completed_samples"] != expected:
                raise ValueError(f"Incomplete source evaluation: {run}, {split}, {subset}")
    return {"run": run, "report": report, "raw_dir": raw_dir, "prepared": prepared,
            "ids": ids, "common": common, "source_report_sha256": sha256(report_path)}


def _cached_sample(task):
    import torch
    from water_metrics.metrics import gwcnn_compatible_metrics
    from src.confidence import cluster_waters_vdw

    sid, split, raw_file, truth_file, is_common, thresholds, cutoff = task
    raw = torch.load(raw_file, map_location="cpu", weights_only=True)
    positions, scores, center = raw["candidate_pos"], raw["confidence"], raw["center"]
    if positions.ndim != 2 or positions.shape[1] != 3 or scores.shape != (len(positions),) or center.numel() != 3:
        raise ValueError(f"Invalid cached tensor shapes: {raw_file}")
    if not all(torch.isfinite(t).all() for t in (positions, scores, center)) or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError(f"Invalid cached coordinates or confidence: {raw_file}")
    truth = xyz_records(water_records(Path(truth_file)))
    if bool(len(truth)) != is_common:
        raise ValueError(f"Reference/common-subset disagreement: {sid}")
    output = []
    with torch.inference_mode():
        for threshold in thresholds:
            # Threshold changes which points pull each centroid; recluster the raw
            # candidates, never just filter the already-clustered 0.5 predictions.
            selected, _ = cluster_waters_vdw(positions, scores, threshold=threshold)
            xyz = selected.numpy() + center.reshape(3).numpy()
            metrics = gwcnn_compatible_metrics(xyz, truth, cutoffs=(cutoff,))
            metrics.update(id=sid, split=split, threshold=threshold, in_common_subset=is_common,
                           candidate_count=len(positions), confidence_pass_count=int((scores >= threshold).sum()))
            output.append(metrics)
    return sid, split, output


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows, expected, cutoff):
    from water_metrics.metrics import finalize_metric_totals, init_metric_totals, update_metric_totals

    totals = init_metric_totals((cutoff,))
    for row in rows:
        update_metric_totals(totals, row)
    result = finalize_metric_totals(totals)
    result.update(expected_samples=expected, completed_samples=len(rows),
                  candidate_count_mean=sum(r["candidate_count"] for r in rows) / max(len(rows), 1),
                  confidence_pass_count_mean=sum(r["confidence_pass_count"] for r in rows) / max(len(rows), 1))
    return result


def _check_baseline(summary, source, cutoff):
    tag = f"{cutoff:.1f}".replace(".", "p")
    keys = ["samples", "pred_count_total", "ref_count_total", "count_mae", f"tp_{tag}", f"fp_{tag}", f"fn_{tag}",
            f"precision@{cutoff:.1f}", f"recall@{cutoff:.1f}", f"f1@{cutoff:.1f}",
            f"matched_rmsd_{tag}", f"matched_coord_mae_{tag}"]
    for key in keys:
        a, b = summary[key], source[key]
        if not ((math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)):
            raise ValueError(f"Threshold 0.5 regression: {key}: cache sweep={a}, original evaluation={b}")


def sweep_model(source, args):
    mode = source["report"]["proposal_mode"]
    tasks = [(sid, split, source["raw_dir"] / f"{sid}_final.pt", source["prepared"] / "references" / f"{sid}_water.pdb",
              sid in source["common"][split], args.thresholds, args.cutoff)
             for split in args.splits for sid in source["ids"][split]]
    outputs = {}
    if args.workers:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_worker_setup) as executor:
            futures = [executor.submit(_cached_sample, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                sid, split, rows = future.result()
                outputs[split, sid] = rows
                if index % 25 == 0 or index == len(tasks):
                    print(f"{mode}: cached samples {index}/{len(tasks)}", flush=True)
    else:
        for index, task in enumerate(tasks, 1):
            sid, split, rows = _cached_sample(task)
            outputs[split, sid] = rows
            if index % 25 == 0 or index == len(tasks):
                print(f"{mode}: cached samples {index}/{len(tasks)}", flush=True)
    report = {"run_dir": str(source["run"]), "proposal_mode": mode,
              "source_report_sha256": source["source_report_sha256"], "source_settings": source["report"]["settings"],
              "raw_cache_dir": str(source["raw_dir"]), "training_performed": False, "model_inference_performed": False,
              "matching": source["report"]["matching"], "selection": source["report"]["selection"],
              "cutoff": args.cutoff, "thresholds": {}, "failures": []}
    for index, threshold in enumerate(args.thresholds):
        grouped = {}
        for split in args.splits:
            rows = [outputs[split, sid][index] for sid in source["ids"][split]]
            paired = [row for row in rows if row["in_common_subset"]]
            payload = {"all": _summarize(rows, len(rows), args.cutoff),
                       "common_with_water": _summarize(paired, len(source["common"][split]), args.cutoff)}
            if threshold == 0.5:
                for subset in payload:
                    _check_baseline(payload[subset], source["report"]["thresholds"]["0.5"][split][subset], args.cutoff)
            grouped[split] = payload
            tag = f"{threshold:g}".replace(".", "p")
            folder = args.out_dir / mode
            write_json(folder / f"metrics_{split}_threshold_{tag}.json", dict(payload, per_file=rows))
            _write_csv(folder / f"per_sample_{split}_threshold_{tag}.csv", rows)
        report["thresholds"][str(threshold)] = grouped
    write_json(args.out_dir / mode / "metrics_summary.json", report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs=2, required=True, help="One original and one amino-prior run")
    parser.add_argument("--out-dir", type=Path, required=True, help="New empty output directory; existing evaluations remain untouched")
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--cutoff", type=float, default=2.5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    args.thresholds = sorted(set(float(x) for x in args.thresholds.split(",")))
    args.splits = args.splits.split(",")
    if not args.thresholds or any(not math.isfinite(t) or not 0 <= t <= 1 for t in args.thresholds):
        parser.error("Thresholds must be finite and in [0,1]")
    if len(set(args.splits)) != len(args.splits) or not args.splits or any(s not in {"validation", "test"} for s in args.splits):
        parser.error("Splits must be unique validation/test names")
    if args.workers < 0 or not math.isfinite(args.cutoff) or args.cutoff <= 0:
        parser.error("Workers must be nonnegative and cutoff finite and positive")
    args.run_dirs = [p.resolve() for p in args.run_dirs]
    args.out_dir = args.out_dir.resolve()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("Output directory is nonempty; choose a new directory")
    return args


def main(argv=None):
    args = parse_args(argv)
    _worker_setup()
    sources = [inspect_source(run, args.splits) for run in args.run_dirs]
    if {s["report"]["proposal_mode"] for s in sources} != {"original", "amino_prior"}:
        raise ValueError("Supply exactly one original and one amino-prior run")
    for source in sources:
        if args.cutoff not in source["report"]["cutoffs"]:
            raise ValueError(f"Requested cutoff absent from source evaluation: {args.cutoff}")
        for split in args.splits:
            if source["ids"][split] != sources[0]["ids"][split] or source["common"][split] != sources[0]["common"][split]:
                raise ValueError("Models do not use identical evaluation samples")
        for key in ("dataset_sha256", "steps", "water_ratio", "method", "seed"):
            if source["report"]["settings"][key] != sources[0]["report"]["settings"][key]:
                raise ValueError(f"Models differ in evaluation setting: {key}")
    reports = {s["report"]["proposal_mode"]: sweep_model(s, args) for s in sources}
    comparison = []
    metric_keys = ("pred_count_mean", "count_mae", f"precision@{args.cutoff:.1f}", f"recall@{args.cutoff:.1f}",
                   f"f1@{args.cutoff:.1f}", f"matched_rmsd_{args.cutoff:.1f}".replace(".", "p"),
                   f"matched_coord_mae_{args.cutoff:.1f}".replace(".", "p"))
    for split in args.splits:
        for subset in ("common_with_water", "all"):
            for threshold in args.thresholds:
                original = reports["original"]["thresholds"][str(threshold)][split][subset]
                prior = reports["amino_prior"]["thresholds"][str(threshold)][split][subset]
                row = {"split": split, "subset": subset, "threshold": threshold, "samples": int(original["samples"])}
                for key in metric_keys:
                    row[f"original_{key}"] = original[key]
                    row[f"amino_prior_{key}"] = prior[key]
                    row[f"delta_{key}"] = prior[key] - original[key]
                comparison.append(row)
    _write_csv(args.out_dir / "comparison.csv", comparison)
    write_json(args.out_dir / "comparison.json", {"cutoff": args.cutoff, "thresholds": args.thresholds,
               "training_performed": False, "model_inference_performed": False,
               "baseline_0p5_checked": 0.5 in args.thresholds, "models": reports, "comparison": comparison})
    print(f"Cache-only threshold sweep complete: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
