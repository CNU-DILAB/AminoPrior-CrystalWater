#!/usr/bin/env python3
"""Train the upstream WatGNN model on native PDB structures.

This wrapper only supplies the missing dataset loop in the upstream repository.
The model, input construction, augmentation, loss, optimizer, and scheduler are
kept from the upstream implementation so that the experiment uses the paper
protocol rather than the residue-centric NPZ adapter.
Optional probe-budget ablations are explicit modes; the default grid protocol
retains the upstream probe construction.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--watgnn-source",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "watgnn_upstream",
        help="Directory containing the upstream WatGNN Python modules.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "prepared",
        help="Dataset root with train/, validation/, test/ and manifests/.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "watgnn",
        help="Output directory for checkpoints, logs and predictions.",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=30,
        help="Stop training after this many epochs without validation-loss improvement. Use 0 to disable.",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="Minimum validation-loss decrease required to reset early stopping.",
    )
    parser.add_argument("--probe-mode", choices=["grid", "grid_residue", "amino_prior", "random_gaussian"], default="grid")
    parser.add_argument("--random-probes-per-residue", type=int, default=4,
                        help="random_gaussian mode: probes drawn per residue from N(protein centroid, sigma^2 I)")
    parser.add_argument("--random-probe-sigma", type=float, default=0.0,
                        help="random_gaussian sigma in Angstrom; 0 = std of the centred protein coordinates "
                             "(WaterFlow scaled_gaussian), 30 = SuperWater tr_sigma_max")
    parser.add_argument("--random-probe-label-cutoff", type=float, default=2.5)
    parser.add_argument("--grid-probes-per-residue", type=int, default=4,
                        help="Original grid probes retained per active residue in grid_residue mode")
    parser.add_argument("--amino-model-path", type=Path, default=None)
    parser.add_argument("--amino-model-py", type=Path, default=None)
    parser.add_argument("--amino-prior-device", default="auto")
    parser.add_argument("--amino-prior-batch-size", type=int, default=128)
    parser.add_argument("--amino-prior-probes-per-residue", type=int, default=4)
    parser.add_argument("--amino-prior-count-mode", choices=["match_grid", "residue"], default="match_grid",
                        help="match_grid: match original probe count per residue; residue: legacy fixed quota")
    parser.add_argument("--amino-prior-label-cutoff", type=float, default=2.5)
    args = parser.parse_args()
    if args.probe_mode == "grid_residue" and args.grid_probes_per_residue < 1:
        parser.error("--grid-probes-per-residue must be positive")
    if args.probe_mode == "random_gaussian":
        if args.random_probes_per_residue < 1 or args.random_probe_sigma < 0 or args.random_probe_label_cutoff <= 0:
            parser.error("random_gaussian needs positive probes per residue/label cutoff and nonnegative sigma")
        if args.batch_size != 1 and not args.eval_only:
            parser.error("random_gaussian probe offsets are padded per structure; use --batch-size 1")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_ids(data_root: Path, split: str, limit: int | None) -> list[Path]:
    manifest = data_root / "manifests" / f"{split}.txt"
    ids = [line.strip() for line in manifest.read_text().splitlines() if line.strip()]
    if limit is not None:
        ids = ids[:limit]
    return [data_root / split / structure_id / "watgnn.pdb" for structure_id in ids]


def import_upstream(source: Path):
    sys.path.insert(0, str(source))
    from watgnn_config import config
    from watgnn_input import read_paths
    from watgnn_input_preprocess import merge_pdb_dicts, transform
    from watgnn_models import Model

    return config, read_paths, merge_pdb_dicts, transform, Model


def configure(config: dict, args: argparse.Namespace, device: torch.device) -> dict:
    # These values are the published WatGNN training settings and the upstream
    # repository defaults. Only the device, output paths, and batch size are run
    # controls supplied by this wrapper.
    config.update(
        {
            "device": device,
            "lr": 0.001,
            "n_batch": args.batch_size,
            "grid_start": -4.5,
            "interval": 4.5,
            "n_grid": 2,
            "water_cutoff": 4.5,
            "crop": True,
            "crop_radius": 15.0,
            "random_rotation": True,
            "shuffle": True,
            "debug": False,
            "probe_mode": args.probe_mode,
            "grid_probes_per_residue": args.grid_probes_per_residue,
            "amino_model_path": str(args.amino_model_path) if args.amino_model_path is not None else None,
            "amino_model_py": str(args.amino_model_py) if args.amino_model_py is not None else None,
            "amino_prior_device": args.amino_prior_device,
            "amino_prior_batch_size": args.amino_prior_batch_size,
            "amino_prior_probes_per_residue": args.amino_prior_probes_per_residue,
            "amino_prior_count_mode": args.amino_prior_count_mode,
            "amino_prior_label_cutoff": args.amino_prior_label_cutoff,
        }
    )
    if args.probe_mode == "random_gaussian":
        config.update({
            "random_probes_per_residue": args.random_probes_per_residue,
            "random_probe_sigma": args.random_probe_sigma,
            "random_probe_label_cutoff": args.random_probe_label_cutoff,
            "random_probe_seed": args.seed,
        })
    if config["probe_mode"] == "amino_prior" and not config["amino_model_path"]:
        raise ValueError("--amino-model-path is required when --probe-mode amino_prior is used.")
    return config


def validate_probe_count_config(previous: dict, current: dict) -> None:
    if previous.get("probe_mode", "grid") != current.get("probe_mode", "grid"):
        raise ValueError("Probe mode changed; use a new RUN_DIR and train a new model")
    if current.get("probe_mode") == "grid_residue":
        for key, default in (("grid_probes_per_residue", 4), ("n_grid", 2)):
            if previous.get(key, default) != current.get(key, default):
                raise ValueError(f"Probe count setting {key} changed; use a new RUN_DIR and retrain")
        return
    if current.get("probe_mode") == "random_gaussian":
        for key in ("random_probes_per_residue", "random_probe_sigma", "random_probe_label_cutoff"):
            if previous.get(key) != current.get(key):
                raise ValueError(f"Random probe setting {key} changed; use a new RUN_DIR and retrain")
        return
    if current.get("probe_mode", "grid") != "amino_prior":
        return
    old_mode = previous.get("amino_prior_count_mode", "residue")
    new_mode = current.get("amino_prior_count_mode", "residue")
    if old_mode != new_mode:
        raise ValueError(f"Amino-prior count mode changed ({old_mode} -> {new_mode}); use a new RUN_DIR and retrain")
    key = "n_grid" if new_mode == "match_grid" else "amino_prior_probes_per_residue"
    default = 2 if new_mode == "match_grid" else 4
    if previous.get(key, default) != current.get(key, default):
        raise ValueError(f"Probe count setting {key} changed; use a new RUN_DIR and retrain")


def propagate_probe_budget_error(exc: Exception, config: dict) -> None:
    if config.get("probe_mode") == "grid_residue":
        from watgnn_residue_grid import GridProbeBudgetError

        if isinstance(exc, GridProbeBudgetError):
            raise exc
    if config.get("probe_mode") == "amino_prior" and config.get("amino_prior_count_mode") == "match_grid":
        from watgnn_amino_prior import ProbeBudgetError

        if isinstance(exc, ProbeBudgetError):
            raise exc


def make_batch(
    paths: list[Path],
    config: dict,
    read_paths,
    transform,
    merge_pdb_dicts,
):
    transformed = []
    usable = []
    skipped = []
    for path in paths:
        try:
            pdb_dict = read_paths(
                [[str(path), None]],
                water_cutoff=config["water_cutoff"],
                grid_start=config["grid_start"],
                interval=config["interval"],
                n_grid=config["n_grid"],
            )
            # The upstream augmentation assumes at least one target water. The
            # paper's curated set also excludes structures without observed waters.
            if int(pdb_dict["water_pos"].shape[0]) == 0:
                skipped.append({"path": str(path), "reason": "no_below_bcut_water"})
                continue
            if config.get("probe_mode") == "random_gaussian":
                from watgnn_random_probe import attach_random_probes

                attach_random_probes(pdb_dict, config)  # fresh draw per call (global RNG), before crop/rotation
            transformed.append(transform(pdb_dict, config=config))
            usable.append(path)
        except Exception as exc:  # keep one malformed PDB from killing a run
            propagate_probe_budget_error(exc, config)
            skipped.append({"path": str(path), "reason": f"{type(exc).__name__}: {exc}"})

    if not transformed:
        return None, usable, skipped
    return merge_pdb_dicts(transformed), usable, skipped


def save_state(
    run_dir: Path, epoch: int, model, optimizer, scheduler, config: dict,
    is_best: bool = False, early_stopping: dict | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": {
            key: (str(value) if isinstance(value, (Path, torch.device)) else value)
            for key, value in config.items()
        },
    }
    if early_stopping is not None:
        state["early_stopping"] = dict(early_stopping)
    torch.save(state, run_dir / "last.pt")
    torch.save(model.state_dict(), run_dir / f"epoch_{epoch:05d}.dict")
    if is_best:
        torch.save(state, run_dir / "best.pt")
        torch.save(model.state_dict(), run_dir / "best.dict")


def load_state(
    path: Path, model, optimizer, scheduler, device: torch.device,
    config=None, early_stopping: dict | None = None,
) -> int:
    state = torch.load(path, map_location=device, weights_only=False)
    if "model" in state:
        if config is not None:
            validate_probe_count_config(state.get("config", {}), config)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if early_stopping is not None:
            early_stopping.clear()
            early_stopping.update(state.get("early_stopping", {}))
        return int(state["epoch"])
    if config is not None and config.get("probe_mode") == "grid_residue":
        raise ValueError("grid_residue requires a full .pt checkpoint with probe-count metadata, not a bare .dict")
    if config is not None and config.get("probe_mode") == "amino_prior" and config.get("amino_prior_count_mode") == "match_grid":
        raise ValueError("match_grid requires a full .pt checkpoint with probe-count metadata, not a bare .dict")
    model.load_state_dict(state)
    return 0


def restore_early_stopping(
    checkpoint: Path | None, epoch: int, saved: dict,
) -> tuple[float, int, int]:
    if epoch == 0:
        return float("inf"), 0, 0
    fields = ("best_val_loss", "best_epoch", "early_stop_wait")
    state = dict(saved)
    # Older checkpoints keep these counters only in the epoch log.
    if not all(key in state for key in fields) and checkpoint is not None:
        log_path = checkpoint.parent / "train.jsonl"
        if log_path.exists():
            with log_path.open() as log:
                for line in log:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict) and record.get("epoch") == epoch:
                        if all(key in record for key in fields):
                            state = record
    if not all(key in state for key in fields):
        raise ValueError(
            f"Cannot restore early stopping at epoch {epoch}: the checkpoint has no "
            "early-stopping state and its train.jsonl has no matching record. "
            "Keep train.jsonl alongside legacy checkpoints to preserve the best model."
        )
    best_loss = float(state["best_val_loss"])
    best_epoch = int(state["best_epoch"])
    wait = int(state["early_stop_wait"])
    if not np.isfinite(best_loss) or not 0 < best_epoch <= epoch or not 0 <= wait <= epoch:
        raise ValueError(f"Invalid early-stopping state at epoch {epoch}: {state}")
    return best_loss, best_epoch, wait


def evaluate(
    model,
    paths: list[Path],
    config: dict,
    read_paths,
    merge_pdb_dicts,
    transform,
    run_dir: Path,
    split: str,
) -> None:
    """Run the upstream evaluation/post-processing on one PDB split."""
    from watgnn_evaluation import eval_dataset

    eval_dir = run_dir / "evaluation" / split
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_config = dict(config)
    eval_config["state_dict_dir"] = str(run_dir)
    eval_config["log_dir"] = str(eval_dir)
    eval_config["score_cutoff"] = 0.1
    skipped_path = run_dir / "evaluation" / f"{split}_skipped.jsonl"
    # The upstream evaluator raises after repeated allocation failures on one
    # unusually large structure. Evaluate structures independently so one bad
    # item does not discard the predictions already produced for the split.
    with skipped_path.open("a") as skipped:
        for index, path in enumerate(paths):
            dataset = [[str(path), None]]
            try:
                prediction_dir = eval_dir / "predictions" / f"{split}_{index:04d}"
                prediction_dir.mkdir(parents=True, exist_ok=True)
                eval_dataset(
                    model,
                    dataset,
                    [None],
                    eval_config,
                    log_dir=str(eval_dir),
                    log_path=f"watgnn_{split}_{index:04d}.txt",
                    result_pdb_dir=str(prediction_dir),
                    label=split,
                )
            except Exception as exc:
                propagate_probe_budget_error(exc, config)
                skipped.write(
                    json.dumps(
                        {
                            "path": str(path),
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    + "\n"
                )
                skipped.flush()


def validation_loss(
    model,
    paths: list[Path],
    config: dict,
    read_paths,
    transform,
    merge_pdb_dicts,
    batch_size: int,
    seed: int,
) -> dict:
    """Compute a deterministic validation-crop loss for early stopping."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    eval_config = dict(config)
    eval_config["random_rotation"] = False
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_batches = 0
    n_skipped = 0
    with torch.no_grad():
        try:
            for offset in range(0, len(paths) - batch_size + 1, batch_size):
                batch_paths = paths[offset : offset + batch_size]
                pdb_dict, usable, skipped = make_batch(
                    batch_paths, eval_config, read_paths, transform, merge_pdb_dicts
                )
                n_skipped += len(skipped)
                if pdb_dict is None or not usable:
                    continue
                try:
                    _, loss, _ = model(
                        pdb_dict, pdb_path=str(usable[0]), chain=None, save_input=False
                    )
                    if not torch.isfinite(loss):
                        n_skipped += len(usable)
                        continue
                except Exception as exc:
                    propagate_probe_budget_error(exc, config)
                    n_skipped += len(usable)
                    torch.cuda.empty_cache()
                    continue
                total_loss += float(loss.detach().cpu())
                n_batches += 1
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
            if was_training:
                model.train()

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "val_batches": n_batches,
        "val_skipped": n_skipped,
    }


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    config, read_paths, merge_pdb_dicts, transform, Model = import_upstream(
        args.watgnn_source
    )
    configure(config, args, device)
    protocol_path = args.run_dir / "protocol.json"
    if protocol_path.exists():
        validate_probe_count_config(json.loads(protocol_path.read_text()).get("config", {}), config)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    train_paths = load_ids(args.data_root, "train", args.max_train_samples)
    val_paths = load_ids(args.data_root, "validation", args.max_val_samples)
    test_paths = load_ids(args.data_root, "test", None)
    metadata = {
        "protocol": "WatGNN upstream model with native PDB wrapper",
        "source": str(args.watgnn_source),
        "data_root": str(args.data_root),
        "train_paths": len(train_paths),
        "validation_paths": len(val_paths),
        "test_paths": len(test_paths),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "config": {
            key: (str(value) if isinstance(value, (Path, torch.device)) else value)
            for key, value in config.items()
        },
    }
    (args.run_dir / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")

    model = Model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    start_epoch = 0
    resume_path = args.resume
    early_stopping = {}
    if resume_path is None and (args.run_dir / "last.pt").exists() and not args.eval_only:
        resume_path = args.run_dir / "last.pt"
    if resume_path is not None:
        start_epoch = load_state(
            resume_path, model, optimizer, scheduler, device, config,
            early_stopping=early_stopping,
        )

    if args.eval_only:
        start_epoch = load_state(args.resume or (args.run_dir / "last.pt"), model, optimizer, scheduler, device, config)
        evaluate(model, val_paths, config, read_paths, merge_pdb_dicts, transform, args.run_dir, "validation")
        evaluate(model, test_paths, config, read_paths, merge_pdb_dicts, transform, args.run_dir, "test")
        return 0

    skipped_log = args.run_dir / "skipped_structures.jsonl"
    log_path = args.run_dir / "train.jsonl"
    best_val_loss = float("inf")
    best_epoch = 0
    early_stop_wait = 0
    if args.early_stop_patience > 0:
        best_val_loss, best_epoch, early_stop_wait = restore_early_stopping(
            resume_path, start_epoch, early_stopping,
        )
    if start_epoch:
        print(
            f"Resuming from epoch {start_epoch}: next_epoch={start_epoch + 1}, "
            f"lr={optimizer.param_groups[0]['lr']:.8g}, best_epoch={best_epoch}, "
            f"best_val_loss={best_val_loss:.6f}, "
            f"early_stop_wait={early_stop_wait}/{args.early_stop_patience}",
            flush=True,
        )
    with log_path.open("a") as logf, skipped_log.open("a") as skipf:
        for epoch in range(start_epoch, args.epochs):
            if args.early_stop_patience > 0 and early_stop_wait >= args.early_stop_patience:
                print("Early stopping was already reached; no further training is needed.", flush=True)
                break
            epoch_start = time.time()
            model.train()
            order = list(train_paths)
            random.shuffle(order)
            total_loss = 0.0
            n_batches = 0
            n_skipped = 0
            for offset in range(0, len(order) - args.batch_size + 1, args.batch_size):
                batch_paths = order[offset : offset + args.batch_size]
                pdb_dict, usable, skipped = make_batch(
                    batch_paths, config, read_paths, transform, merge_pdb_dicts
                )
                for item in skipped:
                    skipf.write(json.dumps(item) + "\n")
                n_skipped += len(skipped)
                if pdb_dict is None or not usable:
                    continue
                optimizer.zero_grad(set_to_none=True)
                try:
                    _, loss, metrics = model(
                        pdb_dict, pdb_path=str(usable[0]), chain=None, save_input=False
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss: {loss.item()}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                except Exception as exc:
                    propagate_probe_budget_error(exc, config)
                    optimizer.zero_grad(set_to_none=True)
                    skipf.write(
                        json.dumps(
                            {
                                "path": str(usable[0]),
                                "reason": f"batch_failure: {type(exc).__name__}: {exc}",
                            }
                        )
                        + "\n"
                    )
                    continue
                total_loss += float(loss.detach().cpu())
                n_batches += 1
                if n_batches % 25 == 0:
                    print(
                        f"[epoch {epoch + 1}/{args.epochs}] batch={n_batches} "
                        f"loss={total_loss / n_batches:.5f}",
                        flush=True,
                    )
            val_record = {}
            is_best = False
            if args.early_stop_patience > 0:
                val_record = validation_loss(
                    model,
                    val_paths,
                    config,
                    read_paths,
                    transform,
                    merge_pdb_dicts,
                    args.batch_size,
                    seed=args.seed + 10_000_000,
                )
                val_loss = val_record["val_loss"]
                if val_record["val_batches"] > 0 and val_loss < (best_val_loss - args.early_stop_min_delta):
                    best_val_loss = val_loss
                    best_epoch = epoch + 1
                    early_stop_wait = 0
                    is_best = True
                else:
                    early_stop_wait += 1

            scheduler.step()
            early_stopping = {
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "early_stop_wait": early_stop_wait,
            } if args.early_stop_patience > 0 else None
            save_state(
                args.run_dir, epoch + 1, model, optimizer, scheduler, config,
                is_best=is_best, early_stopping=early_stopping,
            )
            record = {
                "epoch": epoch + 1,
                "batches": n_batches,
                "skipped": n_skipped,
                "train_loss": total_loss / max(n_batches, 1),
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_sec": time.time() - epoch_start,
            }
            if args.early_stop_patience > 0:
                record.update(val_record)
                record.update(
                    {
                        "best_val_loss": best_val_loss,
                        "best_epoch": best_epoch,
                        "early_stop_wait": early_stop_wait,
                        "early_stop_patience": args.early_stop_patience,
                    }
                )
            logf.write(json.dumps(record) + "\n")
            logf.flush()
            print(json.dumps(record), flush=True)
            if args.early_stop_patience > 0 and early_stop_wait >= args.early_stop_patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: "
                    f"best_val_loss={best_val_loss:.6f} at epoch {best_epoch}",
                    flush=True,
                )
                break

    if not args.skip_eval:
        evaluate(model, val_paths, config, read_paths, merge_pdb_dicts, transform, args.run_dir, "validation")
        evaluate(model, test_paths, config, read_paths, merge_pdb_dicts, transform, args.run_dir, "test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
