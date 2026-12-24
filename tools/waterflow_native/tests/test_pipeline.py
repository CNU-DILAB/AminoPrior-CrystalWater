from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from waterflow_native.common import ROOT, UPSTREAM, water_pdb
from waterflow_native.launch import parse_red30_embedding_split
from waterflow_native.pipeline import parse_args, training_commands
from waterflow_native.prepare_data import prepare


@pytest.fixture
def native(tmp_path):
    root = tmp_path / "native"
    manifest = root / "manifests"
    manifest.mkdir(parents=True)
    groups = {"train": ["TRN1_A", "TRN2_A"], "validation": ["VAL1_A"], "test": ["TST1_A", "ZERO_A"]}
    for split, ids in groups.items():
        (manifest / f"{split}.txt").write_text("\n".join(ids) + "\n")
        for sid in ids:
            folder = root / "superwater_shared" / sid
            folder.mkdir(parents=True)
            # Two complete alanines, enough context to exercise actual GVP edges.
            atom_rows = []
            serial = 1
            for resid, offset in ((1, 0.0), (2, 4.0)):
                for name, element, xyz in (("N", "N", (0, 0, 0)), ("CA", "C", (1.4, 0.2, 0)),
                                           ("C", "C", (2.4, 1, 0)), ("O", "O", (2.5, 2.2, 0)),
                                           ("CB", "C", (1.5, -1.2, 0.2))):
                    x, y, z = xyz
                    atom_rows.append(f"ATOM  {serial:5d} {name:^4s} ALA A{resid:4d}    "
                                     f"{x + offset:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{10.0:6.2f}          {element:>2s}\n")
                    serial += 1
            (folder / f"{sid}_protein_processed.pdb").write_text("".join(atom_rows) + "END\n")
            coords = np.asarray([[1.0, 3.2, 0]]) if sid == "ZERO_A" else np.asarray([[1.0, 3.2, 0], [5.5, 3.5, 0]])
            scores = [0.8] if sid == "ZERO_A" else None  # B=80 removes this observed water under B<40.
            (folder / f"{sid}_water.pdb").write_text(water_pdb(coords, scores))
    return root


def test_vendor_matches_archive_and_documented_patches():
    patches = {"WaterFlow-main/scripts/train.py": "train_epoch_end.patch",
               "WaterFlow-main/scripts/train_confidence.py": "confidence_epoch_end.patch",
               "WaterFlow-main/scripts/generate_esm_embeddings.py": "esm_residue_segmentation.patch",
               "WaterFlow-main/src/flow.py": "batched_knn.patch"}
    # Git metadata of the upstream repository is not kept in the source tree: its
    # .gitignore would hide figures/ and its .gitattributes would send the Git LFS
    # pointer files in checkpoints/ through LFS when this folder is put under Git.
    omitted = {"WaterFlow-main/.gitignore", "WaterFlow-main/.gitattributes"}
    if not (ROOT / "WaterFlow-main.zip").is_file():
        pytest.skip("Unmodified WaterFlow-main.zip is not shipped; place it in tools/ to run this check")
    with zipfile.ZipFile(ROOT / "WaterFlow-main.zip") as archive:
        for entry in archive.infolist():
            if entry.filename in omitted:
                assert not (ROOT / "waterflow" / entry.filename).exists(), entry.filename
            elif not entry.is_dir():
                path = ROOT / "waterflow" / entry.filename
                original = archive.read(entry.filename)
                if entry.filename in patches:
                    difference = "".join(difflib.unified_diff(
                        original.decode().splitlines(keepends=True), path.read_text().splitlines(keepends=True),
                        fromfile=entry.filename, tofile=entry.filename))
                    assert difference == (ROOT / "waterflow_native" / "patches" / patches[entry.filename]).read_text()
                else:
                    assert path.read_bytes() == original, entry.filename


def test_prepare_preserves_empty_test_and_targets(native, tmp_path):
    prepared = tmp_path / "prepared"
    protocol = prepare(native, native / "manifests", prepared)
    assert protocol["splits"]["test"] == {"all": 2, "with_water": 1, "empty_reference_ids": ["ZERO_A"]}
    assert (prepared / "manifests" / "test_all_ids.txt").read_text() == "TST1_A\nZERO_A\n"
    assert (prepared / "manifests" / "test.txt").read_text() == "TST1_A_final\n"
    assert (prepared / "references" / "ZERO_A_water.pdb").read_text() == "END\n"
    assert prepare(native, native / "manifests", prepared)["dataset_sha256"] == protocol["dataset_sha256"]
    with pytest.raises(ValueError, match="settings changed"):
        prepare(native, native / "manifests", prepared, bcut=30)


def test_embedding_manifest_preserves_chains_and_cache_keys(tmp_path):
    structures = tmp_path / "structures"
    manifest = tmp_path / "all.txt"
    keys = ["11KP_A_final", "11KP_B_final", "MULTI_A_B_final"]
    for key in keys:
        sid = key.removesuffix("_final")
        folder = structures / sid
        folder.mkdir(parents=True)
        (folder / f"{key}.pdb").write_text("END\n")
    manifest.write_text("# prepared RED30 keys\n\n" + "\n".join(keys) + "\n")
    entries = parse_red30_embedding_split(manifest, structures)
    assert [entry["cache_key"] for entry in entries] == keys
    assert [entry["pdb_id"] for entry in entries] == ["11KP_A", "11KP_B", "MULTI_A_B"]
    assert [entry["struc_path"].parent.name for entry in entries] == ["11KP_A", "11KP_B", "MULTI_A_B"]
    assert len({entry["struc_path"] for entry in entries}) == len(keys)
    manifest.write_text("MISSING_A_final\n")
    with pytest.raises(FileNotFoundError, match="MISSING_A_final"):
        parse_red30_embedding_split(manifest, structures)
    manifest.write_text("11KP_A\n")
    with pytest.raises(ValueError, match="Expected RED30"):
        parse_red30_embedding_split(manifest, structures)


def test_embedding_launch_resolves_manifest_before_cache_reuse(native, tmp_path):
    prepared = tmp_path / "prepared"
    prepare(native, native / "manifests", prepared)
    embedding_dir = prepared / "cache" / "esm"
    embedding_dir.mkdir(parents=True)
    keys = (prepared / "manifests" / "all.txt").read_text().splitlines()
    for key in keys:
        torch.save({"residue_embeddings": torch.zeros(2, 1536), "test_only": True}, embedding_dir / f"{key}.pt")
    command = [sys.executable, "-m", "waterflow_native.launch", "--module", "scripts.generate_esm_embeddings",
               "--structures", str(prepared / "structures"), "--", "--pdb_list", str(prepared / "manifests" / "all.txt"),
               "--base_pdb_dir", str(prepared / "structures"), "--processed_dir", str(prepared / "cache"), "--device", "cpu"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg", HF_HUB_OFFLINE="1")
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=60)
    assert result.returncode == 0, result.stdout
    assert "No entries to process. Done." in result.stdout
    assert "Loading ESM3 model" not in result.stdout
    assert sorted(path.stem for path in embedding_dir.glob("*.pt")) == sorted(keys)


def test_default_commands_match_official_training_defaults(monkeypatch):
    sys.path.insert(0, str(UPSTREAM))
    from scripts import train, train_confidence

    monkeypatch.setattr(sys, "argv", ["train", "--train_list", "train", "--val_list", "val",
                                     "--base_pdb_dir", "data", "--processed_dir", "cache"])
    upstream_flow = train.parse_args()
    monkeypatch.setattr(sys, "argv", ["confidence", "--flow_run_dir", "flow", "--train_list", "train",
                                     "--val_list", "val", "--candidate_dir", "candidates", "--processed_dir", "cache",
                                     "--base_pdb_dir", "data", "--save_dir", "out", "--run_name", "conf"])
    upstream_conf = train_confidence.parse_args()
    args = parse_args([])
    for attr in ("epochs", "batch_size", "grad_accum_steps", "num_workers", "lr", "weight_decay",
                 "hidden_s", "hidden_v", "flow_layers", "n_message_gvps", "n_update_gvps", "eval_steps"):
        assert getattr(args, attr) == getattr(upstream_flow, attr), attr
    for mine, original in (("confidence_epochs", "epochs"), ("confidence_batch_size", "batch_size"),
                           ("confidence_lr", "lr"), ("confidence_weight_decay", "weight_decay")):
        assert getattr(args, mine) == getattr(upstream_conf, original)
    commands = training_commands(args, Path("candidate_cache"))
    assert "--no_filter_by_edia" in commands["flow"]
    assert "--disable_ww" in commands["flow"] and "--disable_wp" in commands["flow"]
    assert "--freeze_backbone" not in commands["confidence"]
    assert "--water_ratio" in commands["candidates"]


def test_frozen_prior_has_exact_count_and_no_grad(native, tmp_path):
    sys.path.insert(0, str(UPSTREAM))
    from src.flow import FlowMatcher
    from src.inference_graph import build_inference_graph
    from torch_geometric.data import Batch
    from waterflow_native.amino_prior import FrozenAminoPrior

    prepared = tmp_path / "prepared"
    prepare(native, native / "manifests", prepared)
    graph = build_inference_graph(prepared / "structures" / "TRN1_A" / "TRN1_A_final.pdb", include_ligands=False)
    assert graph["water"].pos.shape == (0, 3)
    batch = Batch.from_data_list([graph, graph])
    prior = FrozenAminoPrior(prepared / "structures", ROOT / "amino_prior" / "amino_model_md.pt", ROOT / "amino_prior" / "amino_model.py", batch_size=2)
    before = {key: value.clone() for key, value in prior.model.state_dict().items()}
    batch_w = torch.tensor([0, 0, 0, 1, 1])
    result = prior.sample(batch, batch_w, torch.device("cpu"), torch.randn(5, 3))
    assert result.shape == (5, 3)
    assert torch.isfinite(result).all() and not result.requires_grad
    assert not prior.model.training
    assert all(not p.requires_grad for p in prior.model.parameters())
    assert all(torch.equal(before[key], value) for key, value in prior.model.state_dict().items())
    assert FlowMatcher.__name__ == "FlowMatcher"


def test_prior_device_and_cache_cli_defaults(monkeypatch, tmp_path):
    for key in ("AMINO_PRIOR_DEVICE", "AMINO_CACHE_SIZE", "AMINO_CACHE_DIR", "DEVICE"):
        monkeypatch.delenv(key, raising=False)
    args = parse_args(["--prepared-dir", str(tmp_path)])
    assert args.amino_prior_device == args.device == "cuda"
    assert args.amino_cache_size == 4096 and args.amino_disk_cache
    assert args.amino_cache_dir == tmp_path / "cache" / "amino_prior"
    assert parse_args(["--device", "cpu"]).amino_prior_device == "cpu"
    assert parse_args(["--device", "cuda:1"]).amino_prior_device == "cuda:1"
    monkeypatch.setenv("AMINO_PRIOR_DEVICE", "cpu")
    assert parse_args([]).amino_prior_device == "cpu"
    monkeypatch.setenv("AMINO_CACHE_SIZE", "100")
    monkeypatch.setenv("AMINO_CACHE_DIR", str(tmp_path / "pools"))
    args = parse_args(["--amino-prior-device", "cuda", "--amino-cache-size", "4096", "--no-amino-disk-cache"])
    for command in training_commands(args, tmp_path).values():
        assert command[command.index("--amino-prior-device") + 1] == "cuda"
        assert command[command.index("--amino-cache-size") + 1] == "4096"
        assert command[command.index("--amino-cache-dir") + 1] == str(tmp_path / "pools")
        assert "--no-amino-disk-cache" in command
    for flags in (["--amino-cache-size", "-1"], ["--amino-batch-size", "0"]):
        with pytest.raises(SystemExit):
            parse_args(flags)


@pytest.fixture
def prior_case(native, tmp_path):
    from waterflow_native.amino_prior import FrozenAminoPrior

    sys.path.insert(0, str(UPSTREAM))
    prepared = tmp_path / "prepared"
    prepare(native, native / "manifests", prepared)

    def factory(**overrides):
        options = dict(structures=prepared / "structures", checkpoint=ROOT / "amino_prior" / "amino_model_md.pt",
                       model_py=ROOT / "amino_prior" / "amino_model.py", device="cpu", batch_size=2,
                       cache_dir=tmp_path / "pools")
        options.update(overrides)
        return FrozenAminoPrior(**options)

    return prepared, factory


def test_pool_cache_preserves_predictions_selection_and_rng(prior_case, monkeypatch):
    from src.inference_graph import build_inference_graph
    from torch_geometric.data import Batch

    prepared, factory = prior_case
    uncached = factory(cache_size=0, cache_dir=None)
    cached = factory()
    graph = build_inference_graph(prepared / "structures" / "TRN1_A" / "TRN1_A_final.pdb", include_ligands=False)
    batch = Batch.from_data_list([graph])
    batch_w = torch.zeros(3, dtype=torch.long)
    fallback = torch.randn(3, 3)
    rng_before = torch.get_rng_state().clone()
    reference = uncached.sample(batch, batch_w, torch.device("cpu"), fallback,
                                torch.Generator().manual_seed(37))
    actual = cached.sample(batch, batch_w, torch.device("cpu"), fallback,
                           torch.Generator().manual_seed(37))
    assert torch.equal(actual, reference)
    monkeypatch.setattr(cached, "_compute_pool", lambda *a: pytest.fail("RAM cache should skip inference"))
    replay = cached.sample(batch, batch_w, torch.device("cpu"), fallback,
                           torch.Generator().manual_seed(37))
    assert torch.equal(actual, replay)
    assert torch.equal(rng_before, torch.get_rng_state())
    pool = cached._pool("TRN1_A_final", 2)
    seed = 99
    expected = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:3]]
    assert torch.equal(cached.sample(batch, batch_w, torch.device("cpu"), fallback,
                                    torch.Generator().manual_seed(seed)), expected)
    assert pool.device.type == "cpu" and not pool.requires_grad
    assert cached.cache_info()["computed_pools"] == 1


def test_disk_pool_reuse_after_lru_eviction_and_restart(prior_case, monkeypatch):
    _, factory = prior_case
    first = factory(cache_size=1)
    expected = first._pool("TRN1_A_final", 2).clone()
    first._pool("TRN2_A_final", 2)
    assert len(first.cache) == 1
    monkeypatch.setattr(first, "_compute_pool", lambda *a: pytest.fail("Evicted pool should load from disk"))
    assert torch.equal(first._pool("TRN1_A_final", 2), expected)
    assert first.disk_hits == 1 and first.cache_misses == 2
    restarted = factory()
    monkeypatch.setattr(restarted, "_compute_pool", lambda *a: pytest.fail("Restart should reuse disk pool"))
    assert torch.equal(restarted._pool("TRN1_A_final", 2), expected)
    assert restarted.disk_hits == 1 and restarted.cache_misses == 0
    assert len(list(restarted.cache_dir.glob("*/*.pt"))) == 2
    assert not list(restarted.cache_dir.rglob("*.tmp"))


def test_pool_cache_invalidates_changed_inputs_and_settings(prior_case, tmp_path):
    prepared, factory = prior_case
    prior = factory()
    prior._pool("TRN1_A_final", 1)
    prior._pool("TRN1_A_final", 2)
    assert prior.cache_misses == 2
    structure = prepared / "structures" / "TRN1_A" / "TRN1_A_final.pdb"
    structure.write_text(structure.read_text() + "REMARK cache invalidation test\n")
    prior._pool("TRN1_A_final", 1)
    assert prior.cache_misses == 3
    assert factory(batch_size=1).namespace_hash != prior.namespace_hash
    checkpoint = tmp_path / "other_model.pt"
    state = torch.load(ROOT / "amino_prior" / "amino_model_md.pt", map_location="cpu", weights_only=False)
    state["cache_test_marker"] = True
    torch.save(state, checkpoint)
    assert factory(checkpoint=checkpoint).namespace_hash != prior.namespace_hash
    model_py = tmp_path / "other_model.py"
    model_py.write_text((ROOT / "amino_prior" / "amino_model.py").read_text() + "\n# cache invalidation test\n")
    assert factory(model_py=model_py).namespace_hash != prior.namespace_hash


def test_corrupt_or_unwritable_disk_cache_does_not_stop_training(prior_case, tmp_path, caplog):
    _, factory = prior_case
    prior = factory()
    expected = prior._pool("TRN1_A_final", 2).clone()
    path = next(prior.cache_dir.glob("*/*.pt"))
    path.write_bytes(b"interrupted cache write")
    rebuilt = factory()
    assert torch.equal(rebuilt._pool("TRN1_A_final", 2), expected)
    assert rebuilt.cache_misses == 1 and "Recomputing unreadable" in caplog.text
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("blocked")
    unwritable = factory(cache_dir=blocked)
    assert torch.equal(unwritable._pool("TRN1_A_final", 2), expected)
    assert "Could not persist" in caplog.text
    assert unwritable._pool("TRN1_A_final", 2).device.type == "cpu"
    assert unwritable.memory_hits == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_frozen_prior_keeps_only_cpu_pool_cache(prior_case, monkeypatch):
    _, factory = prior_case
    prior = factory(device="cuda")
    before = {key: value.detach().cpu().clone() for key, value in prior.model.state_dict().items()}
    pool = prior._pool("TRN1_A_final", 2)
    assert next(prior.model.parameters()).is_cuda
    assert pool.shape == (4, 3) and torch.isfinite(pool).all()
    assert pool.device.type == "cpu" and not pool.requires_grad
    assert not prior.model.training and all(not p.requires_grad and p.grad is None for p in prior.model.parameters())
    assert all(torch.equal(before[key], value.cpu()) for key, value in prior.model.state_dict().items())
    monkeypatch.setattr(prior, "_compute_pool", lambda *a: pytest.fail("GPU inference should not repeat"))
    assert torch.equal(prior._pool("TRN1_A_final", 2), pool)
    assert prior.memory_hits == 1


def test_flow_resume_preserves_early_stop_counter(native, tmp_path):
    prepared = tmp_path / "prepared"
    run = tmp_path / "resume"
    prepare(native, native / "manifests", prepared)
    command = [sys.executable, "-m", "waterflow_native.pipeline", "--stage", "flow",
               "--data-root", str(native), "--prepared-dir", str(prepared), "--run-dir", str(run),
               "--encoder-type", "gvp", "--device", "cpu", "--epochs", "2", "--batch-size", "1",
               "--num-workers", "0", "--hidden-s", "16", "--hidden-v", "4", "--flow-layers", "1",
               "--n-message-gvps", "1", "--n-update-gvps", "1", "--selection-metric", "val_loss",
               "--eval-every", "100", "--save-every", "1",
               "--early-stop-patience", "2", "--early-stop-min-delta", "1000000000"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    first = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=120)
    assert first.returncode == 0, first.stdout[-16000:]
    record = json.loads((run / "flow" / "early_stopping.json").read_text())
    assert not record["stopped_early"] and record["epoch"] == 2 and record["bad_epochs"] == 1
    checkpoint_dir = run / "flow" / "checkpoints"
    assert torch.load(checkpoint_dir / "last.pt", weights_only=True)["epoch"] == 2
    # Legacy interrupted runs may have only best.pt, before the first periodic save.
    (checkpoint_dir / "last.pt").unlink()
    for path in checkpoint_dir.glob("epoch_*.pt"):
        path.unlink()
    best_epoch = torch.load(checkpoint_dir / "best.pt", weights_only=True)["epoch"]
    resumed = subprocess.run(command + ["--epochs", "5", "--resume"], cwd=ROOT, env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert resumed.returncode == 0, resumed.stdout[-16000:]
    assert f"best.pt (completed epoch {best_epoch})" in resumed.stdout
    record = json.loads((run / "flow" / "early_stopping.json").read_text())
    assert record["stopped_early"] and record["epoch"] == 3 and record["bad_epochs"] == 2
    checkpoint = run / "flow" / "checkpoints" / "epoch_3.pt"
    assert checkpoint.is_file()
    refused = subprocess.run(command + ["--epochs", "6", "--resume"], cwd=ROOT, env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    assert refused.returncode != 0 and "already reached early stopping" in refused.stdout
    assert not (run / "flow" / "checkpoints" / "epoch_4.pt").exists()


@pytest.mark.parametrize("mode,encoder", [("original", "gvp"), ("amino_prior", "gvp"), ("original", "esm")])
def test_real_train_candidates_confidence_inference(native, tmp_path, mode, encoder):
    run = tmp_path / mode
    prepared = tmp_path / "prepared"
    device = os.environ.get("WATERFLOW_TEST_DEVICE", "cpu")
    workers = os.environ.get("WATERFLOW_TEST_WORKERS", "0")
    confidence_workers = os.environ.get("WATERFLOW_TEST_CONFIDENCE_WORKERS", workers)
    if encoder == "esm":
        prepare(native, native / "manifests", prepared)
        embedding_dir = prepared / "cache" / "esm"
        embedding_dir.mkdir(parents=True)
        # Offline interface fixture, not ESM3 model output or a benchmark input.
        # This exercises the real ESM encoder + confidence branch without downloading weights.
        for structure_dir in (prepared / "structures").iterdir():
            torch.save({"residue_embeddings": torch.zeros(2, 1536), "num_residues": 2,
                        "sequence": "AA", "test_only": True},
                       embedding_dir / f"{structure_dir.name}_final.pt")
    command = [sys.executable, "-m", "waterflow_native.pipeline", "--stage", "all", "--proposal-mode", mode,
               "--data-root", str(native), "--prepared-dir", str(prepared), "--run-dir", str(run),
               "--encoder-type", encoder, "--device", device,
               "--epochs", "5", "--confidence-epochs", "5",
               "--early-stop-patience", "1", "--early-stop-min-delta", "1000000000",
               "--batch-size", "1", "--confidence-batch-size", "1", "--num-workers", workers,
               "--confidence-workers", confidence_workers,
               "--hidden-s", "16", "--hidden-v", "4", "--flow-layers", "1", "--n-message-gvps", "1", "--n-update-gvps", "1",
               "--selection-metric", "val_loss", "--eval-every", "1", "--eval-steps", "3", "--save-every", "10",
               "--candidate-steps", "3", "--candidate-batch-size", "1", "--candidate-water-ratio", "1",
               "--inference-steps", "3", "--water-ratio", "1", "--amino-batch-size", "2", "--thresholds", "0,1"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=240)
    assert result.returncode == 0, result.stdout[-16000:]
    assert "terminate called without an active exception" not in result.stdout
    assert "Exception ignored in:" not in result.stdout
    assert "killed by signal: Aborted" not in result.stdout
    assert (run / "flow" / "checkpoints" / "best.pt").is_file()
    assert (run / "confidence" / "checkpoints" / "best.pt").is_file()
    for stage in ("flow", "confidence"):
        stopping = json.loads((run / stage / "early_stopping.json").read_text())
        assert stopping["stopped_early"] and stopping["epoch"] == 2
        assert stopping["best_epoch"] == stopping["bad_epochs"] == 1
        assert len(stopping["history"]) == 2
        config = json.loads((run / stage / "config.json").read_text())
        if stage == "confidence":
            config = config["confidence_args"]
        assert config["early_stop_patience"] == 1 and config["early_stop_monitor"] == "val_loss"
    assert (run / "flow" / "checkpoints" / "epoch_2.pt").is_file()
    assert not (run / "flow" / "checkpoints" / "epoch_10.pt").exists()
    assert torch.load(run / "flow" / "checkpoints" / "epoch_2.pt", weights_only=False)["epoch"] == 2
    assert torch.load(run / "confidence" / "checkpoints" / "last.pt", weights_only=False)["epoch"] == 1
    report = json.loads((run / "evaluation" / "metrics_summary.json").read_text())
    assert report["failures"] == []
    assert report["confidence_checkpoint_selection"]["metric"] in {
        "validation_auc_pr", "minimum_validation_loss_when_all_auc_pr_undefined"}
    assert report["thresholds"]["0.0"]["test"]["all"]["samples"] == 2
    assert report["thresholds"]["0.0"]["test"]["common_with_water"]["samples"] == 1
    assert report["thresholds"]["1.0"]["test"]["all"]["pred_count_total"] == 0
    rows = json.loads((run / "evaluation" / "metrics_test_threshold_0.json").read_text())["per_file"]
    zero = next(row for row in rows if row["id"] == "ZERO_A")
    assert zero["ref_count"] == zero["tp_2p5"] == zero["fn_2p5"] == 0
    assert zero["fp_2p5"] == zero["pred_count"]
    assert {row["candidate_count"] for row in rows} == {2}
    if mode == "amino_prior":
        config = json.loads((run / "flow" / "config.json").read_text())
        assert config["amino_prior_device"] == device and config["amino_cache_size"] == 4096
        assert "Frozen amino prior cache:" in (run / "flow" / "train.log").read_text()
        assert list((prepared / "cache" / "amino_prior").glob("*/*.pt"))


@pytest.mark.parametrize("mode", ["original", "amino_prior"])
def test_esm_preview_with_prefetched_full_batches(native, tmp_path, mode):
    # More than one batch is important: the old check abandoned prefetched graphs.
    ids = [f"CHECK{i:02d}_A" for i in range(20)]
    source = native / "superwater_shared" / "TRN1_A"
    for sid in ids:
        dest = source.parent / sid
        dest.mkdir()
        for suffix in ("protein_processed.pdb", "water.pdb"):
            shutil.copyfile(source / f"TRN1_A_{suffix}", dest / f"{sid}_{suffix}")
    (native / "manifests" / "train.txt").write_text("\n".join(ids) + "\n")
    prepared = tmp_path / "prepared"
    prepare(native, native / "manifests", prepared)
    embedding_dir = prepared / "cache" / "esm"
    embedding_dir.mkdir(parents=True)
    for key in (prepared / "manifests" / "all.txt").read_text().splitlines():
        torch.save({"residue_embeddings": torch.zeros(2, 1536), "num_residues": 2,
                    "sequence": "AA", "test_only": True}, embedding_dir / f"{key}.pt")
    run = tmp_path / "run"
    workers = os.environ.get("WATERFLOW_TEST_WORKERS", "2")
    command = [sys.executable, "-m", "waterflow_native.pipeline", "--stage", "flow",
               "--proposal-mode", mode, "--data-root", str(native), "--prepared-dir", str(prepared),
               "--run-dir", str(run), "--encoder-type", "esm",
               "--device", os.environ.get("WATERFLOW_TEST_DEVICE", "cpu"),
               "--epochs", "1", "--batch-size", "4", "--num-workers", workers,
               "--hidden-s", "16", "--hidden-v", "4", "--flow-layers", "1",
               "--n-message-gvps", "1", "--n-update-gvps", "1", "--amino-batch-size", "2",
               "--selection-metric", "val_loss", "--eval-every", "100"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
               TRANSFORMERS_CACHE=str(tmp_path / "legacy_hub"), HF_HUB_CACHE=str(tmp_path / "modern_hub"))
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, result.stdout[-16000:]
    for message in ("terminate called without an active exception", "Exception ignored in:",
                    "killed by signal: Aborted", "Using `TRANSFORMERS_CACHE`"):
        assert message not in result.stdout, result.stdout[-16000:]
    assert "Forward pass successful!" in result.stdout
    assert "processed_batches=5, skipped_batches=0" in result.stdout
    config = json.loads((run / "flow" / "config.json").read_text())
    assert config["forward_check_num_workers"] == 0
    assert config["batch_size"] == 4 and config["num_workers"] == int(workers)
    assert torch.load(run / "flow" / "checkpoints" / "last.pt", weights_only=True)["epoch"] == 1

