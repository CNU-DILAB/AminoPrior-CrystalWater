import math

import pytest

from waterflow_native.early_stopping import ValidationEarlyStopping
from waterflow_native.pipeline import parse_args, training_commands


def test_patience_30_stops_after_30_bad_epochs():
    stopper = ValidationEarlyStopping()
    assert not stopper.observe(1, 1.0)
    for epoch in range(2, 31):
        assert not stopper.observe(epoch, 1.0)
    assert stopper.observe(31, 1.0)
    assert stopper.bad_epochs == 30 and stopper.best_epoch == 1


def test_improvement_resets_wait_with_strict_min_delta():
    stopper = ValidationEarlyStopping(patience=2, min_delta=0.1)
    assert not stopper.observe(1, 1.0)
    assert not stopper.observe(2, 0.95)
    assert stopper.bad_epochs == 1
    assert not stopper.observe(3, 0.89)
    assert stopper.bad_epochs == 0 and stopper.best_epoch == 3
    assert not stopper.observe(4, 0.89)
    assert stopper.observe(5, 0.90)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_loss_never_counts_as_improvement(invalid):
    stopper = ValidationEarlyStopping(patience=1)
    assert not stopper.observe(1, 1.0)
    assert stopper.observe(2, invalid)
    assert stopper.best_loss == 1.0 and stopper.history[-1]["val_loss"] is None


def test_zero_patience_disables_stopping():
    stopper = ValidationEarlyStopping(patience=0)
    for epoch in range(1, 100):
        assert not stopper.observe(epoch, 1.0)
    assert not stopper.stopped


def test_resume_restores_the_saved_checkpoint_not_later_history(tmp_path):
    path = tmp_path / "early_stopping.json"
    original = ValidationEarlyStopping(patience=3)
    original.observe(1, 1.0)
    original.observe(2, 1.1)
    original.observe(3, 0.5)
    original.save(path)
    resumed = ValidationEarlyStopping(patience=3)
    assert resumed.restore(path, checkpoint_epoch=2)
    assert resumed.best_loss == 1.0 and resumed.best_epoch == 1
    assert len(resumed.history) == 2 and resumed.bad_epochs == 1
    assert not resumed.observe(3, 1.1)
    assert resumed.observe(4, 1.2)
    with pytest.raises(ValueError, match="settings changed"):
        ValidationEarlyStopping(patience=4).restore(path, 2)
    with pytest.raises(ValueError, match="No early-stop state"):
        ValidationEarlyStopping(patience=3).restore(path, 4)
    assert not ValidationEarlyStopping().restore(tmp_path / "missing.json", 1)


@pytest.mark.parametrize("patience,delta", [(-1, 0), (30, -0.1), (30, math.inf), (30, math.nan)])
def test_invalid_settings_rejected(patience, delta):
    with pytest.raises(ValueError):
        ValidationEarlyStopping(patience=patience, min_delta=delta)


def test_cli_defaults_and_environment_reach_each_training_stage(monkeypatch, tmp_path):
    monkeypatch.delenv("EARLY_STOP_PATIENCE", raising=False)
    monkeypatch.delenv("EARLY_STOP_MIN_DELTA", raising=False)
    assert parse_args([]).early_stop_patience == 30
    monkeypatch.setenv("EARLY_STOP_PATIENCE", "7")
    monkeypatch.setenv("EARLY_STOP_MIN_DELTA", "0.01")
    args = parse_args([])
    assert args.early_stop_patience == 7 and args.early_stop_min_delta == 0.01
    for mode in ("original", "amino_prior"):
        args = parse_args(["--proposal-mode", mode, "--early-stop-patience", "30"])
        commands = training_commands(args, tmp_path)
        for stage in ("flow", "confidence"):
            command = commands[stage]
            assert command[command.index("--early-stop-patience") + 1] == "30"
    assert parse_args(["--early-stop-patience", "0"]).early_stop_patience == 0
    with pytest.raises(SystemExit):
        parse_args(["--early-stop-min-delta", "nan"])
