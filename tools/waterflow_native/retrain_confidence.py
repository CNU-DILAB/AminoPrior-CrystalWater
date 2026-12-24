"""Fork a completed WaterFlow run and retrain only its confidence stage."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from .common import ROOT, check_device, normalize_cache_environment, read_ids, sha256, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="New empty output directory")
    parser.add_argument("--accept-radius", type=float, default=2.5)
    parser.add_argument("--label-mode", choices=["hard", "soft"], default="hard")
    parser.add_argument("--soft-width", type=float, default=1.0,
                        help="Soft transition width, centered at accept-radius; ignored by hard labels")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--early-stop-patience", type=int)
    parser.add_argument("--early-stop-min-delta", type=float)
    parser.add_argument("--confidence-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.source_run_dir, args.run_dir = args.source_run_dir.resolve(), args.run_dir.resolve()
    if not math.isfinite(args.accept_radius) or args.accept_radius <= 0:
        parser.error("accept-radius must be finite and positive")
    if not math.isfinite(args.soft_width) or not 0 < args.soft_width <= 2 * args.accept_radius:
        parser.error("soft-width must be finite, positive and <= 2 * accept-radius")
    if any(value is not None and value < 1 for value in (args.epochs, args.batch_size)):
        parser.error("epochs and batch-size must be positive")
    if any(value is not None and value < 0 for value in (args.num_workers, args.early_stop_patience)):
        parser.error("worker count and patience must be nonnegative")
    if args.early_stop_min_delta is not None and (not math.isfinite(args.early_stop_min_delta) or args.early_stop_min_delta < 0):
        parser.error("early-stop-min-delta must be finite and nonnegative")
    return args


def plan_experiment(args):
    source, destination = args.source_run_dir, args.run_dir
    if source == destination or destination.is_symlink() or (destination.exists() and
            (not destination.is_dir() or any(destination.iterdir()))):
        raise FileExistsError(f"Use a new empty RUN_DIR; existing results will not be overwritten: {destination}")
    outer = json.loads((source / "protocol.json").read_text())
    flow = json.loads((source / "flow/config.json").read_text())
    conf = json.loads((source / "confidence/config.json").read_text())
    saved = conf["confidence_args"]
    mode = outer["proposal_mode"]
    if mode not in ("original", "amino_prior") or flow.get("proposal_mode", "original") != mode:
        raise ValueError("Source proposal modes disagree")
    if conf["flow_config"] != flow:
        raise ValueError("Source confidence architecture/config differs from the flow config")
    prepared = Path(outer["prepared_dir"]).resolve()
    if json.loads((prepared / "protocol.json").read_text())["dataset_sha256"] != outer["dataset_sha256"]:
        raise ValueError("Prepared dataset differs from the source training dataset")
    checkpoint = source / "flow/checkpoints/best.pt"
    flow_hash = sha256(checkpoint)
    if not saved.get("init_from") or sha256(Path(saved["init_from"])) != flow_hash:
        raise ValueError("Source confidence was not initialized from this flow checkpoint")
    candidate_dir = Path(saved["candidate_dir"]).resolve()
    keys = set()
    for name, split in (("train_list", "train"), ("val_list", "validation")):
        if Path(saved[name]).resolve() != prepared / "manifests" / f"{split}.txt":
            raise ValueError(f"Source {name} differs from the prepared RED30 manifest")
        keys.update(read_ids(Path(saved[name])))
    missing = [key for key in sorted(keys) if not (candidate_dir / f"{key}.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"Source candidate cache incomplete: {len(missing)} missing, e.g. {missing[:3]}")
    source_evaluation = source / "evaluation/metrics_summary.json"
    flow_cache_source = None
    if source_evaluation.is_file():
        evaluation = json.loads(source_evaluation.read_text())
        settings = evaluation["settings"]
        for key, expected in (("flow_checkpoint", flow_hash), ("flow_config", sha256(source / "flow/config.json")),
                              ("dataset_sha256", outer["dataset_sha256"])):
            if settings[key] != expected:
                raise ValueError(f"Existing evaluation {key} differs from the source flow")
        cache_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
        flow_cache_source = source / "evaluation/raw" / cache_key
        if json.loads((flow_cache_source / "settings.json").read_text()) != settings:
            raise ValueError("Source evaluation cache settings disagree")
    half_width = args.soft_width / 2
    target = {"accept_radius": args.accept_radius, "hard_label": args.label_mode == "hard",
              "r_in": args.accept_radius - half_width, "r_out": args.accept_radius + half_width}
    patience = args.early_stop_patience if args.early_stop_patience is not None else outer.get("early_stop_patience", 30)
    min_delta = args.early_stop_min_delta if args.early_stop_min_delta is not None else outer.get("early_stop_min_delta", 0.)
    gradient_checkpointing = (args.confidence_gradient_checkpointing if args.confidence_gradient_checkpointing is not None
                             else saved.get("confidence_gradient_checkpointing", True))
    command = [sys.executable, "-m", "waterflow_native.launch", "--module", "scripts.train_confidence",
               "--proposal-mode", mode, "--structures", str(prepared / "structures"),
               "--amino-model-path", str(flow.get("amino_model_path", ROOT / "amino_prior" / "amino_model_md.pt")),
               "--amino-model-py", str(flow.get("amino_model_py", ROOT / "amino_prior" / "amino_model.py")),
               "--amino-prior-device", str(flow.get("amino_prior_device", args.device)),
               "--seed", str(outer.get("seed", 42)), "--early-stop-patience", str(patience),
               "--early-stop-min-delta", str(min_delta),
               "--confidence-gradient-checkpointing" if gradient_checkpointing else "--no-confidence-gradient-checkpointing",
               "--", "--flow_run_dir", str(destination / "flow"),
               "--candidate_dir", str(candidate_dir), "--save_dir", str(destination), "--run_name", "confidence",
               "--init_from", str(destination / "flow/checkpoints/best.pt"),
               "--device", args.device, "--strict_cache"]
    for key in ("train_list", "val_list", "processed_dir", "base_pdb_dir", "geometry_cache_name", "max_candidates",
                "epochs", "batch_size", "grad_accum_steps", "num_workers", "lr", "weight_decay", "grad_clip",
                "warmup_steps", "eta_min_factor", "scheduler", "plateau_factor", "plateau_patience", "plateau_min_lr", "log_level"):
        value = {"epochs": args.epochs, "batch_size": args.batch_size, "num_workers": args.num_workers}.get(key)
        if value is None:
            value = saved.get(key)
        if value is not None:
            command += [f"--{key}", str(value)]
    for key in ("freeze_backbone", "fused_adamw", "include_mates"):
        if saved.get(key):
            command.append(f"--{key}")
    command.append("--use_amp" if saved.get("use_amp", True) else "--no-use_amp")
    for key in ("r_in", "r_out", "accept_radius"):
        command += [f"--{key}", str(target[key])]
    if target["hard_label"]:
        command.append("--hard_label")
    protocol = dict(outer)
    protocol.update(run_dir=str(destination), stage="confidence_retrain", early_stop_patience=patience,
                    early_stop_min_delta=min_delta, confidence_label_spec=target,
                    confidence_retrain={"source_run_dir": str(source), "flow_checkpoint_sha256": flow_hash,
                        "candidate_dir": str(candidate_dir), "training_candidate_files": len(keys),
                        "flow_cache_source": str(flow_cache_source) if flow_cache_source else None,
                        "flow_retrained": False, "amino_model_retrained": False,
                        "source_protocol_sha256": sha256(source / "protocol.json"),
                        "source_confidence_config_sha256": sha256(source / "confidence/config.json"),
                        "source_target": {key: saved.get(key) for key in target}})
    return {"source": source, "destination": destination, "command": command, "protocol": protocol}


def prepare_experiment(plan):
    destination = plan["destination"]
    if destination.is_symlink() or (destination.exists() and any(destination.iterdir())):
        raise FileExistsError(f"Output directory is no longer empty: {destination}")
    for relative in ("flow/config.json", "flow/checkpoints/best.pt"):
        source_file, target_file = plan["source"] / relative, destination / relative
        target_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target_file)
        if sha256(source_file) != sha256(target_file):
            raise ValueError(f"Flow copy verification failed: {relative}")
    write_json(destination / "protocol.json", plan["protocol"])
    write_json(destination / "confidence_retrain_plan.json", {"argv": plan["command"],
               "label_spec": plan["protocol"]["confidence_label_spec"],
               "reuse": plan["protocol"]["confidence_retrain"]})


def main(argv=None):
    import shlex

    normalize_cache_environment()
    args = parse_args(argv)
    plan = plan_experiment(args)
    print(shlex.join(plan["command"]), flush=True)
    if args.dry_run:
        print(json.dumps(plan["protocol"]["confidence_retrain"], indent=2))
        return
    check_device(args.device)
    prepare_experiment(plan)
    subprocess.run(plan["command"], cwd=ROOT, check=True)
    config = json.loads((args.run_dir / "confidence/config.json").read_text())["confidence_args"]
    for key, expected in plan["protocol"]["confidence_label_spec"].items():
        if config[key] != expected:
            raise RuntimeError(f"Confidence training ignored target setting {key}")
    print(f"Confidence-only retraining complete: {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
