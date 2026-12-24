from __future__ import annotations

import os
from multiprocessing import resource_tracker
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset
from torch_geometric.data import HeteroData

from waterflow_native.checkpointing import checkpoint_epoch, latest_flow_checkpoint
from waterflow_native.common import UPSTREAM, normalize_cache_environment
from waterflow_native.runtime import configure_data_loading, graph_dataloader, preview_batch


class WorkerGraphs(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        graph = HeteroData()
        graph["protein"].pos = torch.full((2, 3), float(index))
        graph.index = torch.tensor([index])
        graph.worker_pid = torch.tensor([os.getpid()])
        graph.file_system = torch.tensor([torch.multiprocessing.get_sharing_strategy() == "file_system"])
        graph.cuda_initialized = torch.tensor([torch.cuda.is_initialized()])
        graph.tracker_inheritable = torch.tensor([
            os.get_inheritable(resource_tracker.getfd())
        ])
        return graph


def test_spawned_workers_use_filename_sharing_and_stay_off_cuda():
    previous = torch.multiprocessing.get_sharing_strategy()
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
        loader = graph_dataloader(WorkerGraphs(), batch_size=2, num_workers=2,
                                  persistent_workers=True, prefetch_factor=2)
        assert loader.multiprocessing_context.get_start_method() == "spawn"
        try:
            for _ in range(3):
                indices = []
                for batch in loader:
                    indices.extend(batch.index.tolist())
                    assert batch.file_system.all() and not batch.cuda_initialized.any()
                    assert not batch.tracker_inheritable.any()
                    assert (batch.worker_pid != os.getpid()).all()
                assert indices == list(range(8))
                assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible_devices
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()
    finally:
        torch.multiprocessing.set_sharing_strategy(previous)


def test_single_process_loader_remains_supported():
    loader = graph_dataloader(WorkerGraphs(), batch_size=2, num_workers=0)
    assert loader.multiprocessing_context is None
    assert torch.equal(next(iter(loader))["protein"].pos[:2], torch.zeros(2, 3))


def test_preview_preserves_batch_sampler_without_starting_training_workers(monkeypatch):
    loader = graph_dataloader(WorkerGraphs(), batch_sampler=[[6, 2, 4], [1, 0]],
                              num_workers=8, prefetch_factor=4)

    def unexpected_iteration(self):
        pytest.fail("The startup preview must not iterate the multiprocessing loader")

    monkeypatch.setattr(type(loader), "__iter__", unexpected_iteration)
    batch = preview_batch(loader)
    assert batch.index.tolist() == [6, 2, 4]
    assert (batch.worker_pid == os.getpid()).all()
    assert loader.num_workers == 8 and loader.prefetch_factor == 4
    assert loader._iterator is None


@pytest.mark.parametrize("modern_cache", [None, "/modern/hub"])
def test_legacy_cache_migrates_without_changing_an_explicit_modern_cache(monkeypatch, modern_cache):
    monkeypatch.setenv("TRANSFORMERS_CACHE", "/legacy/hub")
    monkeypatch.setenv("HF_HUB_CACHE", "")
    if modern_cache is None:
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    else:
        monkeypatch.setenv("HF_HUB_CACHE", modern_cache)
    normalize_cache_environment()
    assert "TRANSFORMERS_CACHE" not in os.environ
    assert os.environ["HF_HUB_CACHE"] == (modern_cache or "/legacy/hub")


def test_no_legacy_cache_does_not_override_defaults(monkeypatch):
    monkeypatch.delenv("TRANSFORMERS_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    normalize_cache_environment()
    assert "HF_HUB_CACHE" not in os.environ


def test_runtime_covers_both_official_training_loaders(monkeypatch):
    monkeypatch.syspath_prepend(str(UPSTREAM))
    from src import dataset

    original = dataset.DataLoader
    previous = torch.multiprocessing.get_sharing_strategy()
    stage = SimpleNamespace(__name__="scripts.train_confidence", DataLoader=original)
    try:
        configure_data_loading(stage)
        assert dataset.DataLoader is stage.DataLoader is graph_dataloader
        assert torch.multiprocessing.get_sharing_strategy() == "file_system"
    finally:
        dataset.DataLoader = original
        torch.multiprocessing.set_sharing_strategy(previous)


def training_state(epoch):
    return {"epoch": epoch, "optimizer_step_count": epoch * 2,
            "model_state_dict": {"weight": torch.ones(1)}, "optimizer_state_dict": {}}


def test_resume_prefers_latest_saved_epoch_and_supports_best_only(tmp_path):
    assert latest_flow_checkpoint(tmp_path) is None
    best = tmp_path / "best.pt"
    torch.save(training_state(5), best)
    assert latest_flow_checkpoint(tmp_path) == best and checkpoint_epoch(best) == 5
    periodic = tmp_path / "epoch_10.pt"
    torch.save(training_state(10), periodic)
    assert latest_flow_checkpoint(tmp_path) == periodic
    last = tmp_path / "last.pt"
    torch.save(training_state(12), last)
    assert latest_flow_checkpoint(tmp_path) == last
    torch.save(training_state(15), best)
    assert latest_flow_checkpoint(tmp_path) == best
    torch.save(training_state(15), last)
    assert latest_flow_checkpoint(tmp_path) == last


def test_resume_does_not_hide_incomplete_checkpoints(tmp_path):
    torch.save({"epoch": 5, "model_state_dict": {}}, tmp_path / "best.pt")
    with pytest.raises(ValueError, match="Incomplete flow training"):
        latest_flow_checkpoint(tmp_path)


def test_failed_atomic_checkpoint_write_preserves_previous_model(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(UPSTREAM))
    from scripts.train import save_checkpoint

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "last.pt"
    save_checkpoint(model, optimizer, None, None, 1, 2, path)
    before = path.read_bytes()

    def fail_save(payload, handle):
        handle.write(b"partial archive")
        raise OSError("simulated write failure")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="simulated write failure"):
        save_checkpoint(model, optimizer, None, None, 2, 4, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
