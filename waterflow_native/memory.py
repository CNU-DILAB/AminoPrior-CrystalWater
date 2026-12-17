"""Activation checkpointing without changing the official model's parameters."""
from __future__ import annotations

from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint


def _checkpointed_forward(self, x_dict, edge_index_dict, pos_dict, cached_edge_attr_dict=None):
    if not self.training or not torch.is_grad_enabled():
        return self._uncheckpointed_forward(x_dict, edge_index_dict, pos_dict, cached_edge_attr_dict)

    def run(features, edges, positions, cached):
        # The official block assigns into x_dict; retain the saved input mapping
        # for backward recomputation and for the next checkpointed block.
        return self._uncheckpointed_forward(dict(features), edges, positions, cached)

    return checkpoint(run, x_dict, edge_index_dict, pos_dict, cached_edge_attr_dict,
                      use_reentrant=False, preserve_rng_state=True)


def enable_confidence_checkpointing(model):
    """Checkpoint confidence GVP blocks, leaving state_dict keys unchanged."""
    for block in model.updater.blocks:
        if not hasattr(block, "_uncheckpointed_forward"):
            block._uncheckpointed_forward = block.forward
            block.forward = MethodType(_checkpointed_forward, block)
    return model
