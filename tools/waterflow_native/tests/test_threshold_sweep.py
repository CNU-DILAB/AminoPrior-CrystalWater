from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from waterflow_native.common import ROOT, sha256, water_pdb, write_json
from waterflow_native.threshold_sweep import _cached_sample, _worker_setup, inspect_source, main


@pytest.fixture
def cached_runs(tmp_path):
    _worker_setup()
    from water_metrics.metrics import finalize_metric_totals, gwcnn_compatible_metrics, init_metric_totals, update_metric_totals

    prepared = tmp_path / "prepared"
    write_json(prepared / "protocol.json", {"dataset_sha256": "synthetic-test-only"})
    (prepared / "manifests").mkdir()
    (prepared / "manifests/test_all_ids.txt").write_text("POS_A\nZERO_A\n")
    (prepared / "manifests/test_with_water_ids.txt").write_text("POS_A\n")
    (prepared / "references").mkdir()
    (prepared / "references/POS_A_water.pdb").write_text(water_pdb([[10., 0., 0.]]))
    (prepared / "references/ZERO_A_water.pdb").write_text("END\n")
    prior_weights, prior_definition = tmp_path / "prior.pt", tmp_path / "prior.py"
    prior_weights.write_bytes(b"not model weights: tests must never load a model")
    prior_definition.write_text("raise AssertionError('must not import frozen model')\n")
    runs = []
    for mode, offset in (("original", 0.), ("amino_prior", 0.2)):
        run = tmp_path / mode
        config = {"proposal_mode": mode, "amino_model_path": str(prior_weights), "amino_model_py": str(prior_definition)}
        write_json(run / "flow/config.json", config)
        write_json(run / "confidence/config.json", {"flow_config": config})
        settings = {"dataset_sha256": "synthetic-test-only", "steps": 20, "water_ratio": 8., "method": "euler", "seed": 42}
        for stage in ("flow", "confidence"):
            p = run / stage / "checkpoints/best.pt"
            p.parent.mkdir()
            p.write_bytes(b"invalid checkpoint: cache-only evaluation must not torch.load this")
            settings[f"{stage}_checkpoint"] = sha256(p)
            settings[f"{stage}_config"] = sha256(run / stage / "config.json")
        if mode == "amino_prior":
            settings["amino_prior_runtime"] = {"checkpoint_sha256": sha256(prior_weights),
                "model_definition_sha256": sha256(prior_definition),
                "prior_code_sha256": sha256(ROOT / "waterflow_native/amino_prior.py")}
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
        raw = run / "evaluation/raw" / key
        write_json(raw / "settings.json", settings)
        all_totals, common_totals = init_metric_totals((2.5,)), init_metric_totals((2.5,))
        for sid in ("POS_A", "ZERO_A"):
            torch.save({"candidate_pos": torch.tensor([[offset, 0., 0.], [1. + offset, 0., 0.], [5., 0., 0.]]),
                        "confidence": torch.tensor([.9, .1, .2]), "center": torch.tensor([[10., 0., 0.]])},
                       raw / f"{sid}_final.pt")
            m = gwcnn_compatible_metrics([[10. + offset, 0., 0.]], [[10., 0., 0.]] if sid == "POS_A" else [], cutoffs=(2.5,))
            update_metric_totals(all_totals, m)
            if sid == "POS_A":
                update_metric_totals(common_totals, m)
        all_metrics, common_metrics = finalize_metric_totals(all_totals), finalize_metric_totals(common_totals)
        all_metrics.update(expected_samples=2, completed_samples=2)
        common_metrics.update(expected_samples=1, completed_samples=1)
        write_json(run / "evaluation/metrics_summary.json", {"prepared_dir": str(prepared), "proposal_mode": mode,
                   "settings": settings, "matching": "shared greedy one-to-one", "selection": "official clustering",
                   "cutoffs": [2.5], "thresholds": {"0.5": {"test": {"all": all_metrics, "common_with_water": common_metrics}}},
                   "failures": []})
        runs.append(run)
    return runs


@pytest.mark.parametrize("workers", [0, 2])
def test_cache_only_sweep_matches_baseline_without_loading_models(cached_runs, tmp_path, workers):
    before = {p: sha256(p) for run in cached_runs for p in run.rglob("*") if p.is_file()}
    out = tmp_path / "sweep"
    main(["--run-dirs", *map(str, cached_runs), "--out-dir", str(out), "--thresholds", "0,0.5",
          "--splits", "test", "--workers", str(workers)])
    result = json.loads((out / "comparison.json").read_text())
    assert result["baseline_0p5_checked"]
    assert not result["training_performed"] and not result["model_inference_performed"]
    for mode in ("original", "amino_prior"):
        metrics = result["models"][mode]["thresholds"]
        assert metrics["0.5"]["test"]["all"]["pred_count_total"] == 2
        assert metrics["0.5"]["test"]["common_with_water"]["f1@2.5"] == 1
        assert metrics["0.0"]["test"]["all"]["pred_count_total"] == 4
    assert all(sha256(p) == digest for p, digest in before.items())
    assert (out / "comparison.csv").is_file()
    assert not list(out.rglob("*.pt"))


def test_threshold_reclusters_candidates_instead_of_filtering_old_centroids(cached_runs):
    source = inspect_source(cached_runs[0], ["test"])
    sid, split, rows = _cached_sample(("POS_A", "test", source["raw_dir"] / "POS_A_final.pt",
        source["prepared"] / "references/POS_A_water.pdb", True, [0., .5], 2.5))
    assert rows[0]["matched_rmsd_2p5"] == pytest.approx(.1, abs=1e-6)
    assert rows[1]["matched_rmsd_2p5"] == pytest.approx(0., abs=1.1e-6)


def test_missing_cache_fails_without_inference(cached_runs):
    source = inspect_source(cached_runs[0], ["test"])
    (source["raw_dir"] / "POS_A_final.pt").unlink()
    with pytest.raises(FileNotFoundError, match="cannot infer replacements"):
        inspect_source(cached_runs[0], ["test"])


def test_changed_checkpoint_rejected(cached_runs):
    (cached_runs[0] / "flow/checkpoints/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="flow_checkpoint changed"):
        inspect_source(cached_runs[0], ["test"])


def test_changed_prior_rejected(cached_runs):
    config = json.loads((cached_runs[1] / "flow/config.json").read_text())
    Path(config["amino_model_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen prior changed"):
        inspect_source(cached_runs[1], ["test"])


def test_baseline_disagreement_rejected(cached_runs, tmp_path):
    path = cached_runs[0] / "evaluation/metrics_summary.json"
    data = json.loads(path.read_text())
    data["thresholds"]["0.5"]["test"]["all"]["f1@2.5"] = .1
    write_json(path, data)
    with pytest.raises(ValueError, match="Threshold 0.5 regression"):
        main(["--run-dirs", *map(str, cached_runs), "--out-dir", str(tmp_path / "sweep"),
              "--thresholds", ".5", "--splits", "test", "--workers", "0"])


def test_existing_output_protected(cached_runs, tmp_path):
    out = tmp_path / "sweep"
    out.mkdir()
    (out / "keep.txt").write_text("original results")
    with pytest.raises(SystemExit):
        main(["--run-dirs", *map(str, cached_runs), "--out-dir", str(out), "--splits", "test"])
    assert (out / "keep.txt").read_text() == "original results"
