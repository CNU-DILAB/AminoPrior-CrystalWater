"""Process-local DataLoader settings for the official RED30 training stages."""
from __future__ import annotations

import os
from functools import partial
from multiprocessing import resource_tracker

import torch.multiprocessing as multiprocessing
from torch.utils.data import DataLoader


class CPUWorkerDataLoader(DataLoader):
    def __iter__(self):
        if self.num_workers == 0:
            return super().__iter__()
        # Import-time CUDA probes can run before worker_init_fn under spawn.
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            return super().__iter__()
        finally:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous


def collate_graphs(graphs):
    from torch_geometric.data import Batch

    return Batch.from_data_list(graphs)


def initialize_worker(worker_id, original_init=None):
    # torch_shm_manager must not inherit the spawn resource tracker's alive pipe.
    os.set_inheritable(resource_tracker.getfd(), False)
    multiprocessing.set_sharing_strategy("file_system")
    if original_init is not None:
        original_init(worker_id)


def graph_dataloader(dataset, **kwargs):
    # The official collators are lambdas; use the equivalent picklable function.
    kwargs["collate_fn"] = collate_graphs
    if kwargs.get("num_workers", 0) > 0:
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["worker_init_fn"] = partial(
            initialize_worker, original_init=kwargs.get("worker_init_fn")
        )
    return CPUWorkerDataLoader(dataset, **kwargs)


def preview_batch(loader):
    """Read the startup-check batch without starting the training workers."""
    preview = DataLoader(
        loader.dataset,
        batch_sampler=loader.batch_sampler,
        collate_fn=loader.collate_fn,
        num_workers=0,
        generator=loader.generator,
    )
    return next(iter(preview))


def configure_data_loading(stage):
    from src import dataset

    multiprocessing.set_sharing_strategy("file_system")
    dataset.DataLoader = graph_dataloader
    if stage.__name__ == "scripts.train_confidence":
        stage.DataLoader = graph_dataloader

