from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import pytest
import torch

from waterflow_native.common import upstream_path
from waterflow_native.memory import enable_confidence_checkpointing
from waterflow_native.pipeline import parse_args, training_commands

upstream_path()
from src.constants import EDGE_PP, EDGE_PW
from src.flow import ProteinWaterUpdate


@pytest.fixture
def models():
    device = torch.device(os.environ.get("WATERFLOW_TEST_DEVICE", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(12)
    updater = ProteinWaterUpdate(hidden_dims=(16, 4), layers=2, drop_rate=0.2,
                                  etypes=[EDGE_PP, EDGE_PW]).to(device)
    plain = SimpleNamespace(updater=updater)
    saved = SimpleNamespace(updater=copy.deepcopy(updater))
    enable_confidence_checkpointing(saved)
    pos = {"protein": torch.randn(3, 3, device=device), "water": torch.randn(2, 3, device=device)}
    edges = {EDGE_PP: torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device=device),
             EDGE_PW: torch.tensor([[0, 1, 1, 2], [0, 0, 1, 1]], device=device)}
    features = {key: (torch.randn(len(value), 16, device=device), torch.randn(len(value), 4, 3, device=device))
                for key, value in pos.items()}
    return plain, saved, features, edges, pos


def run_blocks(model, features, edges, pos):
    for block in model.updater.blocks:
        features = block(features, edges, pos, {})
    return features


def test_checkpoint_outputs_gradients_and_dropout_rng_match(models):
    plain, saved, features, edges, pos = models
    results = []
    for model in (plain, saved):
        torch.manual_seed(17)
        inputs = {key: tuple(t.clone().requires_grad_() for t in pair) for key, pair in features.items()}
        original = {key: pair for key, pair in inputs.items()}
        output = run_blocks(model, inputs, edges, pos)
        loss = sum(t.square().mean() for pair in output.values() for t in pair)
        loss.backward()
        results.append((output, {name: p.grad for name, p in model.updater.named_parameters()},
                        [t.grad for pair in original.values() for t in pair], torch.get_rng_state(),
                        torch.cuda.get_rng_state() if pos["protein"].is_cuda else None))
    out_a, grads_a, inputs_a, rng_a, cuda_rng_a = results[0]
    out_b, grads_b, inputs_b, rng_b, cuda_rng_b = results[1]
    for key in out_a:
        for a, b in zip(out_a[key], out_b[key]):
            torch.testing.assert_close(a, b)
    assert grads_a.keys() == grads_b.keys()
    for key, a in grads_a.items():
        b = grads_b[key]
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b)
    for a, b in zip(inputs_a, inputs_b):
        torch.testing.assert_close(a, b)
    assert torch.equal(rng_a, rng_b)
    if cuda_rng_a is not None:
        assert torch.equal(cuda_rng_a, cuda_rng_b)


def test_checkpointing_is_idempotent_and_checkpoint_compatible(models):
    plain, saved, features, edges, pos = models
    before = [block.forward for block in saved.updater.blocks]
    assert enable_confidence_checkpointing(saved) is saved
    assert before == [block.forward for block in saved.updater.blocks]
    assert plain.updater.state_dict().keys() == saved.updater.state_dict().keys()
    plain.updater.load_state_dict(saved.updater.state_dict(), strict=True)


@pytest.mark.parametrize("eval_mode", [False, True])
def test_inference_does_not_checkpoint(models, monkeypatch, eval_mode):
    plain, saved, features, edges, pos = models

    def fail(*a, **kw):
        raise AssertionError("Inference must not checkpoint")

    monkeypatch.setattr("waterflow_native.memory.checkpoint", fail)
    if eval_mode:
        saved.updater.eval()
        output = run_blocks(saved, dict(features), edges, pos)
    else:
        with torch.no_grad():
            output = run_blocks(saved, dict(features), edges, pos)
    assert all(torch.isfinite(t).all() for pair in output.values() for t in pair)


def test_checkpoint_flag_environment_and_command(monkeypatch, tmp_path):
    monkeypatch.delenv("CONFIDENCE_GRADIENT_CHECKPOINTING", raising=False)
    assert parse_args([]).confidence_gradient_checkpointing
    monkeypatch.setenv("CONFIDENCE_GRADIENT_CHECKPOINTING", "0")
    args = parse_args([])
    assert not args.confidence_gradient_checkpointing
    command = training_commands(args, tmp_path)["confidence"]
    assert "--no-confidence-gradient-checkpointing" in command[:command.index("--")]
    assert parse_args(["--confidence-gradient-checkpointing"]).confidence_gradient_checkpointing
