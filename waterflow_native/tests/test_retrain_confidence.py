from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from waterflow_native.common import ROOT, UPSTREAM, sha256, write_json
from waterflow_native.evaluate import rescore_flow_cache, validate_flow_cache
from waterflow_native.retrain_confidence import main, parse_args, plan_experiment, prepare_experiment
from waterflow_native.tests.test_pipeline import native


@pytest.fixture
def source_run(tmp_path):
    prepared = tmp_path / "prepared"
    write_json(prepared / "protocol.json", {"dataset_sha256": "test-data"})
    for split, key in (("train", "TRN_A_final"), ("validation", "VAL_A_final")):
        path = prepared / "manifests" / f"{split}.txt"
        path.parent.mkdir(exist_ok=True)
        path.write_text(key + "\n")
    source = tmp_path / "source"
    flow = {"proposal_mode": "original", "encoder_type": "gvp"}
    write_json(source / "protocol.json", {"proposal_mode": "original", "prepared_dir": str(prepared),
               "dataset_sha256": "test-data", "seed": 42, "early_stop_patience": 30})
    write_json(source / "flow/config.json", flow)
    checkpoint = source / "flow/checkpoints/best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"Only copies: plan tests must not load a network")
    cache = source / "candidates/fixed"
    cache.mkdir(parents=True)
    for key in ("TRN_A_final", "VAL_A_final"):
        (cache / f"{key}.pt").write_bytes(b"source candidate positions")
    args = {"train_list": str(prepared / "manifests/train.txt"), "val_list": str(prepared / "manifests/validation.txt"),
            "candidate_dir": str(cache), "init_from": str(checkpoint), "processed_dir": str(prepared / "cache"),
            "base_pdb_dir": str(prepared / "structures"), "epochs": 50, "batch_size": 8, "num_workers": 4,
            "lr": .0001, "grad_accum_steps": 1, "r_in": .5, "r_out": 1.5, "accept_radius": 1.,
            "hard_label": False, "freeze_backbone": False, "confidence_gradient_checkpointing": True}
    write_json(source / "confidence/config.json", {"flow_config": flow, "confidence_args": args})
    return source


def options(source, destination, *extra):
    return parse_args(["--source-run-dir", str(source), "--run-dir", str(destination), *extra])


def test_default_hard_2p5_and_inherited_training_settings(source_run, tmp_path):
    args = options(source_run, tmp_path / "new")
    plan = plan_experiment(args)
    command = plan["command"]
    assert command[command.index("--accept_radius") + 1] == "2.5"
    assert "--hard_label" in command
    assert command[command.index("--batch_size") + 1] == "8"
    assert command[command.index("--lr") + 1] == "0.0001"
    assert "--freeze_backbone" not in command
    assert plan["protocol"]["confidence_retrain"]["source_target"]["accept_radius"] == 1.
    assert not args.run_dir.exists()


def test_soft_target_centered_on_2p5_and_overrides(source_run, tmp_path):
    plan = plan_experiment(options(source_run, tmp_path / "soft", "--label-mode", "soft", "--epochs", "3",
                                   "--batch-size", "1", "--num-workers", "0", "--device", "cpu"))
    command = plan["command"]
    assert "--hard_label" not in command
    assert command[command.index("--r_in") + 1] == "2.0"
    assert command[command.index("--r_out") + 1] == "3.0"
    assert command[command.index("--epochs") + 1] == "3"
    assert command[command.index("--num_workers") + 1] == "0"


def test_prepare_copies_flow_shares_candidates_and_preserves_source(source_run, tmp_path):
    before = {p: sha256(p) for p in source_run.rglob("*") if p.is_file()}
    args = options(source_run, tmp_path / "new")
    plan = plan_experiment(args)
    prepare_experiment(plan)
    assert sha256(args.run_dir / "flow/checkpoints/best.pt") == sha256(source_run / "flow/checkpoints/best.pt")
    assert not (args.run_dir / "flow/checkpoints/best.pt").is_symlink()
    assert not (args.run_dir / "candidates").exists()
    assert not (args.run_dir / "confidence/checkpoints/best.pt").exists()
    assert all(sha256(p) == h for p, h in before.items())
    with pytest.raises(FileExistsError):
        prepare_experiment(plan)


def test_dry_run_never_checks_cuda_or_creates_output(source_run, tmp_path, monkeypatch):
    monkeypatch.setattr("waterflow_native.retrain_confidence.check_device", lambda *a: pytest.fail("No GPU query"))
    monkeypatch.setattr("waterflow_native.retrain_confidence.subprocess.run", lambda *a, **k: pytest.fail("No training"))
    destination = tmp_path / "dry"
    main(["--source-run-dir", str(source_run), "--run-dir", str(destination), "--dry-run"])
    assert not destination.exists()


def test_general_pipeline_cannot_overwrite_confidence_only_protocol(source_run, tmp_path, monkeypatch):
    from waterflow_native import pipeline

    args = options(source_run, tmp_path / "new")
    prepare_experiment(plan_experiment(args))
    path = args.run_dir / "protocol.json"
    before = path.read_bytes()
    prepared = json.loads(before)["prepared_dir"]
    monkeypatch.setattr(pipeline, "check_device", lambda *a: None)
    with pytest.raises(ValueError, match="confidence-only"):
        pipeline.main(["--stage", "evaluate", "--run-dir", str(args.run_dir),
                       "--prepared-dir", prepared, "--device", "cpu"])
    assert path.read_bytes() == before


def test_missing_candidates_and_nonempty_outputs_are_rejected(source_run, tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        plan_experiment(options(source_run, out))
    assert sentinel.read_text() == "keep"
    (source_run / "candidates/fixed/VAL_A_final.pt").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        plan_experiment(options(source_run, tmp_path / "new"))
    assert not (tmp_path / "new").exists()


def test_changed_dataset_is_rejected(source_run, tmp_path):
    prepared = Path(json.loads((source_run / "protocol.json").read_text())["prepared_dir"])
    write_json(prepared / "protocol.json", {"dataset_sha256": "changed"})
    with pytest.raises(ValueError, match="dataset differs"):
        plan_experiment(options(source_run, tmp_path / "new"))


@pytest.mark.parametrize("flags", [["--accept-radius", "nan"], ["--accept-radius", "0"],
    ["--soft-width", "0"], ["--soft-width", "6"], ["--epochs", "0"], ["--num-workers", "-1"]])
def test_invalid_settings_fail(source_run, tmp_path, flags):
    with pytest.raises(SystemExit):
        options(source_run, tmp_path / "invalid", *flags)


def test_actual_targets_use_2p5_for_both_loss_and_auc_labels():
    sys.path.insert(0, str(UPSTREAM))
    from src.confidence_dataset import ConfidenceDataset

    ds = ConfidenceDataset.__new__(ConfidenceDataset)
    ds.accept_radius, ds.r_in, ds.r_out, ds.hard_label = 2.5, 2., 3., True
    points = torch.tensor([[1., 0., 0.], [2., 0., 0.], [2.5, 0., 0.], [2.5001, 0., 0.], [3., 0., 0.]])
    target, label = ds._compute_targets(points, torch.zeros(1, 3))
    assert torch.equal(target, torch.tensor([1., 1., 1., 0., 0.]))
    assert torch.equal(target, label)
    ds.hard_label = False
    target, label = ds._compute_targets(points, torch.zeros(1, 3))
    assert target[1] == 1 and target[2] == .5 and target[4] == 0
    assert label[2] == 1 and label[3] == 0


def test_flow_cache_accepts_new_head_but_rejects_changed_flow_settings(tmp_path):
    settings = {"flow_checkpoint": "flow", "confidence_checkpoint": "old-head", "flow_config": "config",
                "confidence_config": "old-config", "dataset_sha256": "data", "steps": 20,
                "water_ratio": 8., "method": "euler", "seed": 42}
    write_json(tmp_path / "settings.json", settings)
    (tmp_path / "S_A_final.pt").write_bytes(b"not read by metadata validation")
    new = dict(settings, confidence_checkpoint="new-head", confidence_config="new-config")
    assert validate_flow_cache(tmp_path, new, ["S_A_final"]) == settings
    for field in ("flow_checkpoint", "flow_config", "dataset_sha256", "steps", "water_ratio", "seed"):
        with pytest.raises(ValueError, match="differs"):
            validate_flow_cache(tmp_path, dict(new, **{field: "changed"}), ["S_A_final"])
    with pytest.raises(FileNotFoundError, match="missing"):
        validate_flow_cache(tmp_path, new, ["MISSING"])


def test_cached_positions_are_rescored_and_old_confidences_are_ignored(tmp_path):
    path = tmp_path / "raw.pt"
    points = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
    torch.save({"candidate_pos": points, "center": torch.tensor([2., 3., 4.]),
                "confidence": torch.tensor([float("nan"), -99.])}, path)
    calls = []

    def scorer(model, graph, candidate, device):
        calls.append(candidate.clone())
        return torch.tensor([.8, .3])

    graph = SimpleNamespace(center=torch.tensor([2., 3., 4.]))
    candidate, scores, center = rescore_flow_cache(path, None, graph, "cpu", scorer)
    assert len(calls) == 1 and torch.equal(candidate, points)
    assert torch.equal(scores, torch.tensor([.8, .3]))
    with pytest.raises(ValueError, match="frames differ"):
        rescore_flow_cache(path, None, SimpleNamespace(center=torch.zeros(3)), "cpu", scorer)


@pytest.mark.parametrize("mode", ["original", "amino_prior"])
def test_real_confidence_only_training_and_cached_position_evaluation(native, tmp_path, monkeypatch, mode):
    prepared, source, new = tmp_path / "prepared", tmp_path / "source", tmp_path / "new"
    command = [sys.executable, "-m", "waterflow_native.pipeline", "--stage", "all", "--proposal-mode", mode,
               "--data-root", str(native), "--prepared-dir", str(prepared), "--run-dir", str(source),
               "--encoder-type", "gvp", "--device", "cpu", "--epochs", "1", "--confidence-epochs", "1",
               "--batch-size", "1", "--confidence-batch-size", "1", "--num-workers", "0", "--confidence-workers", "0",
               "--hidden-s", "16", "--hidden-v", "4", "--flow-layers", "1", "--n-message-gvps", "1", "--n-update-gvps", "1",
               "--selection-metric", "val_loss", "--eval-every", "100", "--eval-steps", "3",
               "--candidate-steps", "3", "--candidate-batch-size", "1", "--candidate-water-ratio", "1",
               "--inference-steps", "3", "--water-ratio", "1", "--amino-batch-size", "2"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", HF_HUB_OFFLINE="1")
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, result.stdout[-14000:]
    original_flow_hash = sha256(source / "flow/checkpoints/best.pt")
    original_conf_hash = sha256(source / "confidence/checkpoints/best.pt")
    retrain = [sys.executable, "-m", "waterflow_native.retrain_confidence", "--source-run-dir", str(source),
               "--run-dir", str(new), "--device", "cpu", "--epochs", "1", "--num-workers", "0"]
    trained = subprocess.run(retrain, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=120)
    assert trained.returncode == 0, trained.stdout[-14000:]
    recorded = json.loads((new / "confidence/config.json").read_text())["confidence_args"]
    assert recorded["hard_label"] and recorded["accept_radius"] == 2.5
    assert sha256(source / "flow/checkpoints/best.pt") == original_flow_hash
    assert sha256(source / "confidence/checkpoints/best.pt") == original_conf_hash
    assert sha256(new / "flow/checkpoints/best.pt") == original_flow_hash

    from waterflow_native.evaluate import main as evaluate

    plan = json.loads((new / "protocol.json").read_text())
    raw_source = Path(plan["confidence_retrain"]["flow_cache_source"])
    # A corrupted old SCORE is deliberate: new evaluation must never read it.
    for path in raw_source.glob("*_final.pt"):
        raw = torch.load(path, map_location="cpu", weights_only=True)
        raw["confidence"].fill_(float("nan"))
        torch.save(raw, path)
    monkeypatch.setattr("scripts.inference.build_model_from_config", lambda *a, **kw: pytest.fail("No flow loading/inference"))
    monkeypatch.setattr("waterflow_native.amino_prior.install_prior", lambda *a, **kw: pytest.fail("No amino model needed"))
    evaluate(["--run-dir", str(new), "--device", "cpu", "--splits", "test", "--num-steps", "3", "--water-ratio", "1"])
    report = json.loads((new / "evaluation/metrics_summary.json").read_text())
    assert not report["failures"]
    assert report["confidence_target"]["accept_radius"] == 2.5
    assert not report["flow_cache_reuse"]["old_confidence_scores_reused"]
    assert not report["flow_cache_reuse"]["flow_inference_performed"]
    new_raw = next((new / "evaluation/raw").glob("*"))
    for path in new_raw.glob("*_final.pt"):
        current = torch.load(path, map_location="cpu", weights_only=True)
        old = torch.load(raw_source / path.name, map_location="cpu", weights_only=True)
        assert torch.equal(current["candidate_pos"], old["candidate_pos"])
        assert torch.equal(current["center"], old["center"])
        assert torch.isfinite(current["confidence"]).all()
