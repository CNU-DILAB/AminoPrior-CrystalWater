"""Run an official training stage with a process-local optional prior hook."""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import sys
from pathlib import Path

from .common import DEFAULT_AMINO_CACHE_SIZE, ROOT, check_device, normalize_cache_environment, read_ids, sha256, upstream_path, write_json
from .early_stopping import ValidationEarlyStopping
from .checkpointing import checkpoint_epoch, latest_flow_checkpoint


def parse_red30_embedding_split(split_file: Path, base_pdb_dir: Path) -> list[dict]:
    """Resolve complete RED30 sample IDs without dropping chain suffixes."""
    entries = []
    for key in read_ids(Path(split_file)):
        if not key.endswith("_final") or key == "_final":
            raise ValueError(f"Expected RED30 '<sample_id>_final' entry, got {key!r}")
        sid = key.removesuffix("_final")
        structure_dir = Path(base_pdb_dir) / sid
        for suffix in (".cif", ".pdb"):
            structure = structure_dir / f"{key}{suffix}"
            if structure.is_file():
                break
        else:
            raise FileNotFoundError(f"No prepared RED30 structure for {key!r} in {structure_dir}")
        entries.append({"pdb_id": sid, "struc_path": structure, "cache_key": key})
    return entries


def main():
    normalize_cache_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True, choices=["scripts.train", "scripts.cache_candidates", "scripts.train_confidence", "scripts.generate_esm_embeddings"])
    parser.add_argument("--proposal-mode", default="original", choices=["original", "amino_prior"])
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--amino-model-path", type=Path, default=ROOT / "amino_prior" / "amino_model_md.pt")
    parser.add_argument("--amino-model-py", type=Path, default=ROOT / "amino_prior" / "amino_model.py")
    parser.add_argument("--amino-prior-device")
    parser.add_argument("--amino-batch-size", type=int, default=128)
    parser.add_argument("--amino-cache-size", type=int, default=DEFAULT_AMINO_CACHE_SIZE)
    parser.add_argument("--amino-cache-dir", type=Path)
    parser.add_argument("--amino-disk-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop-patience", type=int, default=30)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--confidence-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    device_parser = argparse.ArgumentParser(add_help=False)
    device_parser.add_argument("--device", default="cuda")
    stage_device, _ = device_parser.parse_known_args(arguments)
    args.amino_prior_device = args.amino_prior_device or stage_device.device
    args.amino_cache_dir = (args.amino_cache_dir or args.structures.parent / "cache" / "amino_prior").resolve()
    if args.amino_batch_size < 1 or args.amino_cache_size < 0:
        parser.error("Amino batch size must be positive and cache size nonnegative")
    stopper = ValidationEarlyStopping(args.early_stop_patience, args.early_stop_min_delta)
    upstream_path()
    import numpy as np
    import torch

    os.environ.setdefault("MPLBACKEND", "Agg")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    metadata = {
        "proposal_mode": args.proposal_mode,
        "base_pdb_dir": str(args.structures.resolve()),
        "amino_model_path": str(args.amino_model_path.resolve()),
        "amino_model_py": str(args.amino_model_py.resolve()),
        "amino_prior_device": args.amino_prior_device, "amino_batch_size": args.amino_batch_size,
        "amino_cache_size": args.amino_cache_size, "amino_cache_dir": str(args.amino_cache_dir),
        "amino_disk_cache": args.amino_disk_cache,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta, "early_stop_monitor": "val_loss",
        "dataloader_start_method": "spawn", "dataloader_sharing_strategy": "file_system",
    }
    frozen_prior = None
    if args.module == "scripts.train":
        metadata["forward_check_num_workers"] = 0
    if args.module == "scripts.train_confidence":
        metadata["confidence_gradient_checkpointing"] = args.confidence_gradient_checkpointing
    if args.proposal_mode == "amino_prior":
        metadata["amino_checkpoint_sha256"] = sha256(args.amino_model_path)
        metadata["amino_definition_sha256"] = sha256(args.amino_model_py)
        if args.module in {"scripts.train", "scripts.cache_candidates"}:
            check_device(args.amino_prior_device)
            from .amino_prior import install_prior
            frozen_prior = install_prior(metadata).frozen_amino_prior
    sys.argv = [args.module] + arguments
    stage = importlib.import_module(args.module)
    if args.module in {"scripts.train", "scripts.train_confidence"}:
        from .runtime import configure_data_loading

        configure_data_loading(stage)
        stage.logger.info("RED30 DataLoader: spawn workers, file_system tensor sharing")
    if args.module == "scripts.train":
        stage._latest_epoch_checkpoint = latest_flow_checkpoint
    if args.module == "scripts.generate_esm_embeddings":
        # The official parser splits at the first underscore, unlike the
        # dataset loader, which correctly removes only the final suffix.
        stage.parse_split_file = parse_red30_embedding_split
    if args.module in {"scripts.train", "scripts.train_confidence"}:
        parse_args = stage.parse_args

        def parse_recorded():
            parsed = parse_args()
            for key, value in metadata.items():
                setattr(parsed, key, value)
            if args.module == "scripts.train" and parsed.resume and stopper.patience > 0:
                run_dir = Path(parsed.save_dir) / parsed.run_name
                checkpoint = stage._latest_epoch_checkpoint(run_dir / "checkpoints")
                if checkpoint is not None:
                    epoch = checkpoint_epoch(checkpoint)
                    stage.logger.info(f"Flow resume checkpoint: {checkpoint} (completed epoch {epoch})")
                    if not stopper.restore(run_dir / "early_stopping.json", epoch):
                        stage.logger.warning("No early-stop history in legacy run; starting a new counter after resume.")
                    if stopper.stopped:
                        raise ValueError("This checkpoint already reached early stopping; disable with --early-stop-patience 0 to continue")
            return parsed

        stage.parse_args = parse_recorded
    if args.module == "scripts.train":
        # Prebuild sequentially to avoid spawning one preprocessing process per
        # host CPU on this shared machine; fail on any silently filtered sample.
        def build_cache(parsed):
            from src.dataset import ProteinWaterDataset
            dataset_kwargs, _, _ = stage._build_dataset_config(parsed)
            for path in (parsed.train_list, parsed.val_list):
                dataset = ProteinWaterDataset(path, parsed.processed_dir, preprocess=True, **dataset_kwargs)
                requested = set(read_ids(Path(path)))
                retained = {entry["cache_key"] for entry in dataset.entries}
                if requested != retained:
                    raise RuntimeError(f"WaterFlow dropped RED30 samples: {sorted(requested - retained)}. Inspect preprocessing_failures.log.")
                if parsed.encoder_type == "esm":
                    for entry in dataset.entries:
                        embedding_file = Path(parsed.processed_dir) / "esm" / f"{entry['cache_key']}.pt"
                        embedding = torch.load(embedding_file, map_location="cpu", weights_only=True)["residue_embeddings"]
                        if embedding.ndim != 2 or embedding.shape[1] != 1536:
                            raise ValueError(f"Expected official ESM3-open 1536-D embeddings: {embedding_file}")

        stage.build_cache = build_cache
    if args.module == "scripts.train_confidence":
        if args.confidence_gradient_checkpointing:
            from .memory import enable_confidence_checkpointing

            build_model = stage.build_confidence_model

            def build_checkpointed_model(*a, **kw):
                return enable_confidence_checkpointing(build_model(*a, **kw))

            stage.build_confidence_model = build_checkpointed_model
            stage.logger.info("Confidence GVP activation checkpointing enabled; batch size and loss unchanged")
        save_checkpoint = stage.save_ckpt
        fallback_loss = float("inf")
        checkpoint_dir = None

        def save_with_fallback(path, model, optimizer, epoch, val_metrics, parsed):
            nonlocal fallback_loss, checkpoint_dir
            save_checkpoint(path, model, optimizer, epoch, val_metrics, parsed)
            checkpoint_dir = Path(path).parent
            loss = val_metrics["loss"]
            if Path(path).name == "last.pt" and math.isfinite(loss) and loss < fallback_loss:
                fallback_loss = loss
                save_checkpoint(checkpoint_dir / "best_val_loss.pt", model, optimizer, epoch, val_metrics, parsed)

        stage.save_ckpt = save_with_fallback

    def epoch_end(epoch, val_loss, run_dir):
        stop = stopper.observe(epoch, val_loss)
        if int(os.environ.get("RANK", "0")) == 0:
            if frozen_prior is not None:
                stage.logger.info(f"Frozen amino prior cache: {frozen_prior.cache_info()}")
            stopper.save(Path(run_dir) / "early_stopping.json")
            if stopper.patience > 0:
                stage.logger.info(f"Early stopping: epoch={epoch} val_loss={val_loss:.6g} "
                                  f"best={stopper.best_loss:.6g} wait={stopper.bad_epochs}/{stopper.patience}")
                if stop:
                    stage.logger.info(f"Early stopping triggered at epoch {epoch}; preserving the selected best checkpoint.")
        return stop

    if args.module == "scripts.train":
        from .runtime import preview_batch

        stage.logger.info("RED30 forward check uses num_workers=0; training worker count is unchanged")
        stage.main(epoch_end=epoch_end, forward_check=preview_batch)
    elif args.module == "scripts.train_confidence":
        stage.main(epoch_end=epoch_end)
    else:
        stage.main()
    if args.module == "scripts.train_confidence":
        if checkpoint_dir is None:
            raise RuntimeError("Confidence training produced no checkpoint")
        best = checkpoint_dir / "best.pt"
        selected_by = "validation_auc_pr"
        if not best.exists():
            fallback = checkpoint_dir / "best_val_loss.pt"
            if not fallback.exists():
                raise RuntimeError("Confidence AUC-PR and validation loss are undefined; no usable checkpoint")
            state = torch.load(fallback, map_location="cpu", weights_only=False)
            selected_by = "minimum_validation_loss_when_all_auc_pr_undefined"
            state["selection_reason"] = selected_by
            torch.save(state, best)
            print("Confidence validation AUC-PR was undefined at every epoch; selected minimum validation loss.", flush=True)
        write_json(checkpoint_dir.parent / "checkpoint_selection.json", {"metric": selected_by, "path": str(best)})


if __name__ == "__main__":
    main()
