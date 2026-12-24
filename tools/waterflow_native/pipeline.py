"""Reproducible WaterFlow flow -> candidates -> confidence RED30 pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from .common import DEFAULT_AMINO_CACHE_SIZE, DEFAULT_DATA, DEFAULT_PREPARED, ROOT, check_device, normalize_cache_environment, read_ids, sha256, write_json


def parse_args(argv=None):
    env = os.environ
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "embeddings", "flow", "candidates", "confidence", "train", "evaluate", "all"], default="train")
    parser.add_argument("--proposal-mode", choices=["original", "amino_prior"], default=env.get("PROPOSAL_MODE", "original"))
    parser.add_argument("--sampling-strategy", choices=["uniform_ball", "scaled_gaussian"],
                        default=env.get("SAMPLING_STRATEGY", "uniform_ball"),
                        help="Official WaterFlow flow prior; uniform_ball is the upstream default. "
                             "scaled_gaussian is the protein-shape-agnostic N(0, std(protein)^2 I) option.")
    parser.add_argument("--data-root", type=Path, default=Path(env.get("DATA_ROOT", DEFAULT_DATA)))
    parser.add_argument("--split-dir", type=Path, default=Path(env["SPLIT_DIR"]) if env.get("SPLIT_DIR") else None)
    parser.add_argument("--shared-dir", type=Path, default=Path(env["DATA_DIR"]) if env.get("DATA_DIR") else None)
    parser.add_argument("--prepared-dir", type=Path, default=Path(env.get("PREPARED_DIR", DEFAULT_PREPARED)))
    parser.add_argument("--run-dir", type=Path, default=Path(env["RUN_DIR"]) if env.get("RUN_DIR") else None)
    parser.add_argument("--encoder-type", choices=["esm", "gvp"], default=env.get("ENCODER_TYPE", "esm"))
    parser.add_argument("--device", default=env.get("DEVICE", "cuda"))
    parser.add_argument("--seed", type=int, default=int(env.get("SEED", 42)))
    parser.add_argument("--epochs", type=int, default=int(env.get("EPOCHS", 200)))
    parser.add_argument("--confidence-epochs", type=int, default=int(env.get("CONFIDENCE_EPOCHS", 50)))
    parser.add_argument("--early-stop-patience", type=int, default=int(env.get("EARLY_STOP_PATIENCE", 30)),
                        help="Stop each trainer after this many non-improving validation-loss epochs; 0 disables")
    parser.add_argument("--early-stop-min-delta", type=float, default=float(env.get("EARLY_STOP_MIN_DELTA", 0.0)))
    parser.add_argument("--batch-size", type=int, default=int(env.get("BATCH_SIZE", 4)))
    parser.add_argument("--confidence-batch-size", type=int, default=int(env.get("CONFIDENCE_BATCH_SIZE", 8)))
    parser.add_argument("--grad-accum-steps", type=int, default=int(env.get("GRAD_ACCUM_STEPS", 1)))
    parser.add_argument("--confidence-grad-accum-steps", type=int, default=int(env.get("CONFIDENCE_GRAD_ACCUM_STEPS", 1)))
    parser.add_argument("--num-workers", type=int, default=int(env.get("NUM_WORKERS", 8)))
    parser.add_argument("--confidence-workers", type=int, default=int(env.get("CONFIDENCE_WORKERS", 4)))
    parser.add_argument("--confidence-gradient-checkpointing", action=argparse.BooleanOptionalAction,
                        default=env.get("CONFIDENCE_GRADIENT_CHECKPOINTING", "1") != "0",
                        help="Recompute confidence GVP activations during backward to reduce GPU memory")
    parser.add_argument("--lr", type=float, default=float(env.get("LR", 1e-3)))
    parser.add_argument("--weight-decay", type=float, default=float(env.get("WEIGHT_DECAY", 1e-4)))
    parser.add_argument("--confidence-lr", type=float, default=float(env.get("CONFIDENCE_LR", 1e-4)))
    parser.add_argument("--confidence-weight-decay", type=float, default=float(env.get("CONFIDENCE_WEIGHT_DECAY", 1e-5)))
    parser.add_argument("--hidden-s", type=int, default=256)
    parser.add_argument("--hidden-v", type=int, default=64)
    parser.add_argument("--flow-layers", type=int, default=3)
    parser.add_argument("--n-message-gvps", type=int, default=2)
    parser.add_argument("--n-update-gvps", type=int, default=2)
    parser.add_argument("--disable-ww", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable-wp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--n-eval-samples", type=int, default=3)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--selection-metric", choices=["blend", "val_loss", "f1", "auc_pr"], default="blend")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--candidate-water-ratio", type=float, default=float(env.get("CANDIDATE_WATER_RATIO", 3.0)))
    parser.add_argument("--candidate-steps", type=int, default=int(env.get("CANDIDATE_STEPS", 100)))
    parser.add_argument("--candidate-batch-size", type=int, default=int(env.get("CANDIDATE_BATCH_SIZE", 8)))
    parser.add_argument("--candidate-seed", type=int, default=int(env.get("CANDIDATE_SEED", 0)))
    parser.add_argument("--water-ratio", type=float, default=float(env.get("WATER_RATIO", 8.0)))
    parser.add_argument("--inference-steps", type=int, default=int(env.get("INFERENCE_STEPS", 20)))
    parser.add_argument("--thresholds", default=env.get("CONFIDENCE_THRESHOLDS", "0.5"))
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--method", choices=["euler", "rk4"], default="euler")
    parser.add_argument("--bcut", type=float, default=40.0)
    parser.add_argument("--amino-model-path", type=Path, default=Path(env.get("AMINO_MODEL_PATH", ROOT / "amino_prior" / "amino_model_md.pt")))
    parser.add_argument("--amino-model-py", type=Path, default=Path(env.get("AMINO_MODEL_PY", ROOT / "amino_prior" / "amino_model.py")))
    parser.add_argument("--amino-prior-device", default=env.get("AMINO_PRIOR_DEVICE"),
                        help="Frozen prior device; defaults to the WaterFlow device")
    parser.add_argument("--amino-batch-size", type=int, default=int(env.get("AMINO_BATCH_SIZE", 128)))
    parser.add_argument("--amino-cache-size", type=int, default=int(env.get("AMINO_CACHE_SIZE", DEFAULT_AMINO_CACHE_SIZE)))
    parser.add_argument("--amino-cache-dir", type=Path, default=Path(env["AMINO_CACHE_DIR"]) if env.get("AMINO_CACHE_DIR") else None)
    parser.add_argument("--amino-disk-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true", help="Resume flow from the latest saved epoch, last.pt, or legacy best.pt")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without creating data or starting training")
    args = parser.parse_args(argv)
    args.amino_prior_device = args.amino_prior_device or args.device
    if args.run_dir is None:
        args.run_dir = ROOT.parent / "outputs" / f"waterflow_{args.proposal_mode}"
    for key in ("data_root", "prepared_dir", "run_dir", "amino_model_path", "amino_model_py"):
        setattr(args, key, getattr(args, key).resolve())
    args.split_dir = (args.split_dir or args.data_root / "manifests").resolve()
    if args.shared_dir:
        args.shared_dir = args.shared_dir.resolve()
    args.amino_cache_dir = (args.amino_cache_dir or args.prepared_dir / "cache" / "amino_prior").resolve()
    if min(args.epochs, args.confidence_epochs, args.batch_size, args.confidence_batch_size,
           args.grad_accum_steps, args.confidence_grad_accum_steps, args.candidate_batch_size) < 1:
        parser.error("Epochs, batch sizes and accumulation steps must be positive")
    if min(args.inference_steps, args.candidate_steps, args.eval_steps) < 2:
        parser.error("Official integrators require at least two time points")
    if not args.water_ratio > 0 or not args.candidate_water_ratio > 0:
        parser.error("Water ratios must be positive")
    if args.early_stop_patience < 0 or not math.isfinite(args.early_stop_min_delta) or args.early_stop_min_delta < 0:
        parser.error("Early-stop patience/min_delta must be finite and nonnegative")
    if args.sampling_strategy != "uniform_ball" and args.proposal_mode != "original":
        parser.error("--sampling-strategy only applies to --proposal-mode original")
    if args.amino_batch_size < 1 or args.amino_cache_size < 0:
        parser.error("Amino batch size must be positive and cache size nonnegative")
    return args


def stage_command(args, module, flags):
    return [sys.executable, "-m", "waterflow_native.launch", "--module", module,
            "--proposal-mode", args.proposal_mode, "--structures", str(args.prepared_dir / "structures"),
            "--amino-model-path", str(args.amino_model_path), "--amino-model-py", str(args.amino_model_py),
            "--amino-prior-device", args.amino_prior_device, "--amino-batch-size", str(args.amino_batch_size),
            "--amino-cache-size", str(args.amino_cache_size), "--amino-cache-dir", str(args.amino_cache_dir),
            "--amino-disk-cache" if args.amino_disk_cache else "--no-amino-disk-cache",
            "--early-stop-patience", str(args.early_stop_patience),
            "--early-stop-min-delta", str(args.early_stop_min_delta),
            "--confidence-gradient-checkpointing" if args.confidence_gradient_checkpointing else "--no-confidence-gradient-checkpointing",
            "--seed", str(args.seed), "--"] + [str(x) for x in flags]


def training_commands(args, candidate_dir):
    data = args.prepared_dir
    manifests = data / "manifests"
    cache = data / "cache"
    structures = data / "structures"
    flow = args.run_dir / "flow"
    shared = ["--processed_dir", cache, "--base_pdb_dir", structures]
    flow_flags = shared + [
        "--train_list", manifests / "train.txt", "--val_list", manifests / "validation.txt",
        "--save_dir", args.run_dir, "--run_name", "flow", "--device", args.device,
        "--encoder_type", args.encoder_type, "--epochs", args.epochs, "--batch_size", args.batch_size,
        "--grad_accum_steps", args.grad_accum_steps, "--num_workers", args.num_workers,
        "--lr", args.lr, "--weight_decay", args.weight_decay,
        "--hidden_s", args.hidden_s, "--hidden_v", args.hidden_v, "--flow_layers", args.flow_layers,
        "--n_message_gvps", args.n_message_gvps, "--n_update_gvps", args.n_update_gvps,
        "--seed", args.seed, "--eval_every", args.eval_every, "--eval_steps", args.eval_steps,
        "--n_eval_samples", args.n_eval_samples, "--save_every", args.save_every,
        "--selection_metric", args.selection_metric,
        "--no_filter_by_edia", "--no_filter_by_bfactor", "--no_filter_by_distance",
        "--max_com_dist", 1e9, "--max_clash_fraction", 1.0, "--min_water_residue_ratio", 0.0,
        "--interface_dist_threshold", 1e9,
    ]
    if args.sampling_strategy != "uniform_ball":  # default stays byte-identical to earlier runs
        flow_flags += ["--sampling_strategy", args.sampling_strategy]
    if args.resume:
        flow_flags.append("--resume")
    # Figure 1A describes PP/PW messages; both released checkpoint configs also
    # explicitly disable WW/WP, unlike the current CLI's ablation defaults.
    if args.disable_ww:
        flow_flags.append("--disable_ww")
    if args.disable_wp:
        flow_flags.append("--disable_wp")
    return {
        "embeddings": stage_command(args, "scripts.generate_esm_embeddings", shared + [
            "--pdb_list", manifests / "all.txt", "--device", args.device]),
        "flow": stage_command(args, "scripts.train", flow_flags),
        "candidates": stage_command(args, "scripts.cache_candidates", shared + [
            "--flow_run_dir", flow, "--pdb_list", manifests / "confidence.txt", "--out_dir", candidate_dir,
            "--water_ratio", args.candidate_water_ratio, "--seed", args.candidate_seed,
            "--num_steps", args.candidate_steps, "--method", args.method,
            "--batch_size", args.candidate_batch_size, "--device", args.device]),
        "confidence": stage_command(args, "scripts.train_confidence", shared + [
            "--flow_run_dir", flow, "--train_list", manifests / "train.txt", "--val_list", manifests / "validation.txt",
            "--candidate_dir", candidate_dir, "--strict_cache", "--save_dir", args.run_dir, "--run_name", "confidence",
            "--init_from", flow / "checkpoints" / "best.pt", "--epochs", args.confidence_epochs,
            "--batch_size", args.confidence_batch_size, "--grad_accum_steps", args.confidence_grad_accum_steps,
            "--num_workers", args.confidence_workers, "--lr", args.confidence_lr,
            "--weight_decay", args.confidence_weight_decay, "--device", args.device]),
    }


def main(argv=None):
    import shlex

    normalize_cache_environment()
    args = parse_args(argv)
    selected = (["prepare", "embeddings", "flow", "candidates", "confidence"]
                if args.stage in {"train", "all"} else [args.stage])
    if args.stage == "all":
        selected.append("evaluate")
    if args.encoder_type == "gvp" and "embeddings" in selected:
        selected.remove("embeddings")
    if args.dry_run:
        commands = training_commands(args, args.run_dir / "candidates" / "CHECKPOINT_AND_SETTINGS_HASH")
        for stage in selected:
            if stage == "prepare":
                print(f"prepare RED30 {args.data_root} -> {args.prepared_dir}")
            elif stage == "evaluate":
                print(f"evaluate predictions without GT inputs; full and common subsets; thresholds={args.thresholds}")
            else:
                print(shlex.join(commands[stage]))
        return
    if selected != ["prepare"]:
        check_device(args.device)
    if "prepare" in selected:
        from .prepare_data import prepare
        result = prepare(args.data_root, args.split_dir, args.prepared_dir, args.bcut, args.shared_dir)
        print(json.dumps(result["splits"], indent=2), flush=True)
    protocol = json.loads((args.prepared_dir / "protocol.json").read_text())
    args.run_dir.mkdir(parents=True, exist_ok=True)
    stage_log = args.run_dir / "stage_commands.jsonl"
    run_spec = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_spec["dataset_sha256"] = protocol["dataset_sha256"]
    archive = ROOT / "WaterFlow-main.zip"
    run_spec["upstream_archive_sha256"] = sha256(archive) if archive.is_file() else None
    run_spec["hyperparameter_policy"] = "paper-specified settings, otherwise supplied official CLI defaults; early stopping is a RED30 user override"
    run_spec["early_stop_monitor"] = "val_loss; independent counters for flow and confidence"
    run_spec["dataloader_start_method"] = "spawn"
    run_spec["dataloader_sharing_strategy"] = "file_system"
    run_spec["red30_adaptations"] = "chain-only, no crystal mates; preserve B<40 targets without extra WaterFlow data culling"
    run_spec["amino_checkpoint_sha256"] = sha256(args.amino_model_path) if args.proposal_mode == "amino_prior" else None
    run_spec["amino_definition_sha256"] = sha256(args.amino_model_py) if args.proposal_mode == "amino_prior" else None
    if args.proposal_mode == "amino_prior":
        run_spec["amino_prior_code_sha256"] = sha256(Path(__file__).with_name("amino_prior.py"))
    if (args.run_dir / "protocol.json").exists():
        previous = json.loads((args.run_dir / "protocol.json").read_text())
        if previous.get("stage") == "confidence_retrain":
            raise ValueError("This is a confidence-only experiment; use waterflow_native.retrain_confidence "
                             "with a new RUN_DIR, or scripts/evaluate_waterflow.sh for evaluation")
        if previous.get("sampling_strategy", "uniform_ball") != run_spec["sampling_strategy"]:
            raise ValueError("sampling_strategy changed in existing RUN_DIR; use a new RUN_DIR")
        for key in ("proposal_mode", "encoder_type", "dataset_sha256", "amino_checkpoint_sha256", "amino_definition_sha256"):
            if previous[key] != run_spec[key]:
                raise ValueError(f"{key} changed in existing RUN_DIR; use a new RUN_DIR")
    write_json(args.run_dir / "protocol.json", run_spec)

    for stage in selected:
        if stage == "prepare":
            continue
        if stage == "embeddings":
            keys = read_ids(args.prepared_dir / "manifests" / "all.txt")
            missing = [key for key in keys if not (args.prepared_dir / "cache" / "esm" / f"{key}.pt").is_file()]
            if not missing:
                print(f"[embeddings] Reusing {len(keys)} existing ESM3 embedding files", flush=True)
                continue
        if stage == "evaluate":
            command = [sys.executable, "-m", "waterflow_native.evaluate", "--run-dir", str(args.run_dir),
                       "--prepared-dir", str(args.prepared_dir), "--device", args.device,
                       "--splits", args.splits, "--thresholds", args.thresholds,
                       "--num-steps", str(args.inference_steps), "--water-ratio", str(args.water_ratio),
                       "--method", args.method, "--seed", str(args.seed),
                       "--amino-prior-device", args.amino_prior_device,
                       "--amino-batch-size", str(args.amino_batch_size),
                       "--amino-cache-size", str(args.amino_cache_size), "--amino-cache-dir", str(args.amino_cache_dir),
                       "--amino-disk-cache" if args.amino_disk_cache else "--no-amino-disk-cache"]
        else:
            ckpt = args.run_dir / "flow" / "checkpoints" / "best.pt"
            fingerprint = {"checkpoint_sha256": sha256(ckpt) if ckpt.exists() else None,
                           "dataset_sha256": protocol["dataset_sha256"], "proposal_mode": args.proposal_mode,
                           "amino_sha256": run_spec["amino_checkpoint_sha256"], "ratio": args.candidate_water_ratio,
                           "amino_definition_sha256": run_spec["amino_definition_sha256"],
                           "steps": args.candidate_steps, "method": args.method, "seed": args.candidate_seed,
                           "batch_size": args.candidate_batch_size}
            if args.proposal_mode == "amino_prior":
                fingerprint.update(amino_prior_device=args.amino_prior_device, amino_batch_size=args.amino_batch_size,
                                   amino_prior_code_sha256=run_spec["amino_prior_code_sha256"])
            cache_key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:20]
            candidate_dir = args.run_dir / "candidates" / cache_key
            command = training_commands(args, candidate_dir)[stage]
            if stage == "flow" and ckpt.exists() and not args.resume:
                raise FileExistsError(f"Flow checkpoint already exists: {ckpt}. Use --resume or --stage candidates.")
            if stage == "confidence" and (args.run_dir / "confidence" / "checkpoints" / "best.pt").exists():
                raise FileExistsError("Confidence model already exists; select another RUN_DIR to retrain.")
            if stage in {"candidates", "confidence"}:
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Train flow first: {ckpt}")
                config = json.loads((args.run_dir / "flow" / "config.json").read_text())
                if config.get("proposal_mode", "original") != args.proposal_mode:
                    raise ValueError("Flow checkpoint and proposal mode disagree")
            if stage == "confidence":
                missing = [key for key in read_ids(args.prepared_dir / "manifests" / "confidence.txt")
                           if not (candidate_dir / f"{key}.pt").exists()]
                if missing:
                    raise FileNotFoundError(f"Generate candidates first; {len(missing)} missing, e.g. {missing[:3]}")
        print(f"\n[{stage}] {shlex.join(command)}", flush=True)
        with stage_log.open("a") as f:
            f.write(json.dumps({"stage": stage, "argv": command}) + "\n")
        subprocess.run(command, cwd=ROOT, check=True)
        if stage == "embeddings":
            missing = [key for key in keys if not (args.prepared_dir / "cache" / "esm" / f"{key}.pt").is_file()]
            if missing:
                raise RuntimeError(f"ESM3 generation failed for {len(missing)} structures, e.g. {missing[:5]}")
    print(f"WaterFlow stage '{args.stage}' completed: {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
