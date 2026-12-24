"""Predict with WaterFlow and evaluate both full and water-positive RED30 splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from .common import DEFAULT_AMINO_CACHE_SIZE, ROOT, check_device, normalize_cache_environment, read_ids, sha256, upstream_path, water_pdb, water_records, write_json, xyz_records


def validate_flow_cache(source: Path, expected: dict, keys: list[str]) -> dict:
    settings = json.loads((source / "settings.json").read_text())
    for key in ("flow_checkpoint", "flow_config", "dataset_sha256", "steps", "water_ratio", "method", "seed", "amino_prior_runtime"):
        if settings.get(key) != expected.get(key):
            raise ValueError(f"Flow cache {key} differs; use --no-reuse-flow-cache to regenerate flow positions")
    missing = [key for key in keys if not (source / f"{key}.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"Flow cache missing {len(missing)} requested samples, e.g. {missing[:3]}")
    return settings


def rescore_flow_cache(path, confidence, graph, device, scorer):
    import torch

    raw = torch.load(path, map_location="cpu", weights_only=True)
    candidate, center = raw["candidate_pos"], raw["center"]
    if candidate.ndim != 2 or candidate.shape[1] != 3 or center.numel() != 3:
        raise ValueError(f"Invalid source flow coordinates: {path}")
    if not torch.isfinite(candidate).all() or not torch.isfinite(center).all():
        raise ValueError(f"Nonfinite source flow coordinates: {path}")
    if not torch.allclose(center.reshape(-1), graph.center.detach().cpu().reshape(-1), atol=1e-5, rtol=0):
        raise ValueError(f"Source flow/protein coordinate frames differ: {path}")
    # Old confidence scores must never be reused for a newly trained head.
    scores = scorer(confidence, graph, candidate, device)
    if scores.shape != (len(candidate),) or not torch.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError(f"Invalid new confidence scores: {path}")
    return candidate, scores, center


def evaluate(args):
    normalize_cache_environment()
    import numpy as np
    import torch

    upstream_path()
    sys.path.insert(0, str(ROOT / "common_metrics"))
    from water_metrics.metrics import finalize_metric_totals, gwcnn_compatible_metrics, init_metric_totals, update_metric_totals
    from src.confidence import build_confidence_model
    from src.inference_graph import build_inference_graph
    from scripts.inference import build_model_from_config
    from scripts.predict_waters import load_checkpoint, score_candidates, select_waters

    check_device(args.device)
    run = args.run_dir
    outer = json.loads((run / "protocol.json").read_text())
    prepared = args.prepared_dir or Path(outer["prepared_dir"])
    data_protocol = json.loads((prepared / "protocol.json").read_text())
    if outer["dataset_sha256"] != data_protocol["dataset_sha256"]:
        raise ValueError("Evaluation dataset differs from training protocol")
    splits = args.splits.split(",")
    if not splits or len(splits) != len(set(splits)) or any(split not in {"train", "validation", "test"} for split in splits):
        raise ValueError(f"Unknown or duplicate split: {args.splits}")
    flow_cache_source = None
    if getattr(args, "reuse_flow_cache", True):
        recorded_source = outer.get("confidence_retrain", {}).get("flow_cache_source")
        flow_cache_source = getattr(args, "flow_cache_source", None) or (Path(recorded_source) if recorded_source else None)
    source_settings = json.loads((flow_cache_source / "settings.json").read_text()) if flow_cache_source else None
    flow_config = json.loads((run / "flow" / "config.json").read_text())
    conf_record = json.loads((run / "confidence" / "config.json").read_text())
    conf_config = conf_record["flow_config"]
    if flow_config.get("proposal_mode", "original") != conf_config.get("proposal_mode", "original"):
        raise ValueError("Flow/confidence checkpoints use different proposal modes")
    if flow_config.get("include_mates", False):
        raise ValueError("RED30 chain crops use models trained without crystal mates")
    flow_checkpoint = args.flow_checkpoint or run / "flow" / "checkpoints" / "best.pt"
    conf_checkpoint = args.confidence_checkpoint or run / "confidence" / "checkpoints" / "best.pt"
    sampling_config = dict(flow_config)
    sampling_config["base_pdb_dir"] = str(prepared / "structures")
    for key in ("amino_model_path", "amino_model_py"):
        override = getattr(args, key)
        if override:
            sampling_config[key] = str(override)
    sampling_config.update(amino_prior_device=args.amino_prior_device or args.device,
                           amino_batch_size=args.amino_batch_size, amino_cache_size=args.amino_cache_size,
                           amino_disk_cache=args.amino_disk_cache,
                           amino_cache_dir=str((args.amino_cache_dir or prepared / "cache" / "amino_prior").resolve()))
    frozen_prior = None
    if sampling_config.get("proposal_mode") == "amino_prior":
        for path_key, hash_key in (("amino_model_path", "amino_checkpoint_sha256"),
                                   ("amino_model_py", "amino_definition_sha256")):
            if sha256(Path(sampling_config[path_key])) != sampling_config[hash_key]:
                raise ValueError(f"Frozen prior {path_key} differs from training")
        if flow_cache_source:
            prior = source_settings.get("amino_prior_runtime", {})
            for key, value in (("checkpoint_sha256", sampling_config["amino_checkpoint_sha256"]),
                               ("model_definition_sha256", sampling_config["amino_definition_sha256"]),
                               ("prior_code_sha256", sha256(Path(__file__).with_name("amino_prior.py")))):
                if prior.get(key) != value:
                    raise ValueError(f"Source flow frozen prior {key} differs from training")
        else:
            check_device(sampling_config.get("amino_prior_device", "cpu"))
            from .amino_prior import install_prior
            frozen_prior = install_prior(sampling_config).frozen_amino_prior
    from src.flow import FlowMatcher

    device = torch.device(args.device)
    matcher = None
    if not flow_cache_source:
        flow = build_model_from_config(flow_config, device)
        load_checkpoint(flow, flow_checkpoint, device)
        matcher = FlowMatcher(flow, sampling_strategy=flow_config.get("sampling_strategy", "uniform_ball"))
    confidence = build_confidence_model(conf_config, device)
    load_checkpoint(confidence, conf_checkpoint, device)
    cutoffs = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    cache_spec = {"flow_checkpoint": sha256(flow_checkpoint), "confidence_checkpoint": sha256(conf_checkpoint),
                  "flow_config": sha256(run / "flow" / "config.json"),
                  "confidence_config": sha256(run / "confidence" / "config.json"),
                  "dataset_sha256": data_protocol["dataset_sha256"], "steps": args.num_steps,
                  "water_ratio": args.water_ratio, "method": args.method, "seed": args.seed}
    if frozen_prior is not None:
        cache_spec["amino_prior_runtime"] = frozen_prior.cache_namespace
    elif flow_cache_source and "amino_prior_runtime" in source_settings:
        cache_spec["amino_prior_runtime"] = source_settings["amino_prior_runtime"]
    if flow_cache_source:
        requested = [f"{sid}_final" for split in splits
                     for sid in read_ids(prepared / "manifests" / f"{split}_all_ids.txt")]
        validate_flow_cache(flow_cache_source, cache_spec, requested)
        cache_spec["flow_positions_source"] = {"raw_dir": str(flow_cache_source.resolve()),
                                               "settings_sha256": sha256(flow_cache_source / "settings.json")}
    cache_hash = hashlib.sha256(json.dumps(cache_spec, sort_keys=True).encode()).hexdigest()[:20]
    out = args.out_dir or run / "evaluation"
    raw_dir = out / "raw" / cache_hash
    raw_dir.mkdir(parents=True, exist_ok=True)
    write_json(raw_dir / "settings.json", cache_spec)
    report = {"run_dir": str(run), "prepared_dir": str(prepared), "cutoffs": cutoffs,
              "proposal_mode": flow_config.get("proposal_mode", "original"),
              "confidence_checkpoint_selection": json.loads((run / "confidence" / "checkpoint_selection.json").read_text()),
              "matching": "shared greedy one-to-one, unchanged from other RED30 models",
              "selection": "official confidence threshold + vdW clustering (1.52 A)",
              "settings": cache_spec, "thresholds": {}}
    report["confidence_target"] = {key: conf_record.get("confidence_args", {}).get(key)
                                   for key in ("accept_radius", "hard_label", "r_in", "r_out")}
    if flow_cache_source:
        report["flow_cache_reuse"] = {"source": str(flow_cache_source), "old_confidence_scores_reused": False,
                                      "flow_inference_performed": False, "amino_inference_performed": False}
    failures = []
    for split in splits:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split}")
        ids = read_ids(prepared / "manifests" / f"{split}_all_ids.txt")
        common = set(read_ids(prepared / "manifests" / f"{split}_with_water_ids.txt"))
        per_threshold = {value: [] for value in args.thresholds}
        for index, sid in enumerate(ids):
            key = f"{sid}_final"
            raw_file = raw_dir / f"{key}.pt"
            try:
                if raw_file.is_file():
                    raw = torch.load(raw_file, weights_only=True)
                    candidate, scores, center = raw["candidate_pos"], raw["confidence"], raw["center"]
                else:
                    sample_seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{sid}".encode()).digest()[:4], "big")
                    torch.manual_seed(sample_seed)
                    graph = build_inference_graph(
                        prepared / "structures" / sid / f"{key}.pdb",
                        encoder_type=flow_config["encoder_type"], processed_dir=prepared / "cache",
                        include_mates=False, include_ligands=flow_config.get("include_ligands", True),
                        cutoff=8.0, max_neighbors=256, cache_key=key)
                    if flow_cache_source:
                        candidate, scores, center = rescore_flow_cache(
                            flow_cache_source / f"{key}.pt", confidence, graph, device, score_candidates)
                    else:
                        integrate = matcher.euler_integrate if args.method == "euler" else matcher.rk4_integrate
                        result = integrate([graph], num_steps=args.num_steps, device=device,
                                           water_ratio=args.water_ratio)[0]
                        candidate = torch.from_numpy(result["water_pred"])
                        if not torch.isfinite(candidate).all():
                            raise ValueError("Flow produced non-finite water coordinates")
                        scores = score_candidates(confidence, graph, candidate, device)
                        if not torch.isfinite(scores).all():
                            raise ValueError("Confidence model produced non-finite scores")
                        center = graph.center.cpu()
                    torch.save({"candidate_pos": candidate, "confidence": scores, "center": center}, raw_file)
                truth_path = prepared / "references" / f"{sid}_water.pdb"
                truth = xyz_records(water_records(truth_path))
                for threshold in args.thresholds:
                    selected, kept_scores = select_waters(candidate, scores, mode="confidence", threshold=threshold)
                    xyz = selected.numpy() + center.numpy()
                    tag = f"{threshold:g}".replace(".", "p")
                    dest = out / f"threshold_{tag}" / split / sid
                    dest.mkdir(parents=True, exist_ok=True)
                    pred_file = dest / "waterflow_pred.pdb"
                    pred_file.write_text(water_pdb(xyz, kept_scores))
                    np.savetxt(dest / f"{sid}_centroid.txt", xyz, fmt="%.8f")
                    np.savetxt(dest / "waterflow_waters.txt", np.column_stack([xyz, kept_scores.numpy()]),
                               fmt="%.8f", header="x y z confidence")
                    metrics = gwcnn_compatible_metrics(xyz, truth, cutoffs=cutoffs)
                    metrics.update(id=sid, prediction_path=str(pred_file), truth_path=str(truth_path),
                                   prediction_exists=True, inference_status="ok", in_common_subset=sid in common,
                                   candidate_count=len(candidate))
                    per_threshold[threshold].append(metrics)
            except Exception as exc:
                failures.append({"split": split, "id": sid, "error": f"{type(exc).__name__}: {exc}"})
                print(f"FAILED {split}/{sid}: {exc}", flush=True)
            if (index + 1) % 10 == 0 or index + 1 == len(ids):
                print(f"{split}: {index + 1}/{len(ids)} structures", flush=True)
        for threshold, rows in per_threshold.items():
            def summarize(selected_rows, expected):
                totals = init_metric_totals(cutoffs)
                for row in selected_rows:
                    update_metric_totals(totals, row)
                summary = finalize_metric_totals(totals)
                summary.update(expected_samples=expected, completed_samples=len(selected_rows))
                return summary

            paired = [row for row in rows if row["in_common_subset"]]
            payload = {"all": summarize(rows, len(ids)), "common_with_water": summarize(paired, len(common)),
                       "per_file": rows}
            tag = f"{threshold:g}".replace(".", "p")
            write_json(out / f"metrics_{split}_threshold_{tag}.json", payload)
            report["thresholds"].setdefault(str(threshold), {})[split] = {k: v for k, v in payload.items() if k != "per_file"}
            fields = ["id", "pred_count", "ref_count", "candidate_count", "tp_2p5", "fp_2p5", "fn_2p5",
                      "precision_2p5", "recall_2p5", "f1_2p5", "matched_rmsd_2p5", "count_abs_error"]
            with (out / f"per_sample_{split}_threshold_{tag}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            summary = payload["common_with_water"]
            print(f"{split} threshold={threshold:g} common n={len(paired)} "
                  f"P={summary['precision@2.5']:.4f} R={summary['recall@2.5']:.4f} F1={summary['f1@2.5']:.4f}", flush=True)
    report["failures"] = failures
    if frozen_prior is not None:
        report["amino_prior_cache"] = frozen_prior.cache_info()
    write_json(out / "metrics_summary.json", report)
    if failures:
        raise RuntimeError(f"{len(failures)} inference failures; see {out / 'metrics_summary.json'}. These were not silently treated as zero predictions.")
    return report


def main(argv=None):
    env = os.environ
    parser = argparse.ArgumentParser(description=__doc__)
    mode = env.get("PROPOSAL_MODE", "original")
    parser.add_argument("--run-dir", type=Path, default=Path(env.get("RUN_DIR", ROOT.parent / "outputs" / f"waterflow_{mode}")))
    parser.add_argument("--prepared-dir", type=Path, default=Path(env["PREPARED_DIR"]) if env.get("PREPARED_DIR") else None)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--flow-checkpoint", type=Path)
    parser.add_argument("--confidence-checkpoint", type=Path)
    parser.add_argument("--flow-cache-source", type=Path,
                        help="Existing raw flow cache; reuse coordinates but recompute confidence")
    parser.add_argument("--reuse-flow-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="Reuse the source flow cache recorded by confidence-only experiments")
    parser.add_argument("--device", default=env.get("DEVICE", "cuda"))
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--thresholds", default=env.get("CONFIDENCE_THRESHOLDS", "0.5"))
    parser.add_argument("--num-steps", type=int, default=int(env.get("INFERENCE_STEPS", 20)))
    parser.add_argument("--water-ratio", type=float, default=float(env.get("WATER_RATIO", 8.0)))
    parser.add_argument("--method", choices=["euler", "rk4"], default="euler")
    parser.add_argument("--seed", type=int, default=int(env.get("SEED", 42)))
    parser.add_argument("--amino-model-path", type=Path)
    parser.add_argument("--amino-model-py", type=Path)
    parser.add_argument("--amino-prior-device", default=env.get("AMINO_PRIOR_DEVICE"))
    parser.add_argument("--amino-batch-size", type=int, default=int(env.get("AMINO_BATCH_SIZE", 128)))
    parser.add_argument("--amino-cache-size", type=int, default=int(env.get("AMINO_CACHE_SIZE", DEFAULT_AMINO_CACHE_SIZE)))
    parser.add_argument("--amino-cache-dir", type=Path, default=Path(env["AMINO_CACHE_DIR"]) if env.get("AMINO_CACHE_DIR") else None)
    parser.add_argument("--amino-disk-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.flow_cache_source is not None and not args.reuse_flow_cache:
        parser.error("--flow-cache-source conflicts with --no-reuse-flow-cache")
    args.thresholds = sorted(set(float(x) for x in args.thresholds.split(",")))
    if not args.thresholds or any(not math.isfinite(x) or not 0 <= x <= 1 for x in args.thresholds):
        parser.error("Confidence thresholds must be finite and within [0,1]")
    if args.num_steps < 2 or not math.isfinite(args.water_ratio) or args.water_ratio <= 0:
        parser.error("num-steps must be >=2 and water-ratio finite and positive")
    if args.amino_batch_size < 1 or args.amino_cache_size < 0:
        parser.error("Amino batch size must be positive and cache size nonnegative")
    evaluate(args)


if __name__ == "__main__":
    main()
