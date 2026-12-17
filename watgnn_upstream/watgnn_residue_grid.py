"""Reduce original grid probes without changing their coordinates or labels."""
from __future__ import annotations

import operator

import torch


class GridProbeBudgetError(ValueError):
    """The requested residue-level grid budget cannot be preserved."""


def select_residue_probes(probe_dict, probes_per_residue=4):
    try:
        budget = operator.index(probes_per_residue)
    except TypeError as exc:
        raise GridProbeBudgetError("grid_probes_per_residue must be a positive integer") from exc
    if budget < 1:
        raise GridProbeBudgetError("grid_probes_per_residue must be a positive integer")
    probes = torch.nonzero(probe_dict["probe_mask_list"] > 0.5, as_tuple=False).flatten()
    residues = probe_dict["resno_list"][probes]
    chosen = []
    for residue in torch.unique(residues, sorted=True):
        candidates = probes[residues == residue]
        if len(candidates) < budget:
            raise GridProbeBudgetError(
                f"Residue {int(residue)} has only {len(candidates)} original grid probes; "
                f"cannot select {budget} without adding or duplicating candidates"
            )
        # Thin the original atom/grid ordering; neither labels nor waters are read.
        offsets = torch.linspace(0, len(candidates) - 1, budget, dtype=torch.float64,
                                 device=probes.device).long()
        chosen.append(candidates[offsets])
    return torch.cat(chosen).sort().values if chosen else probes


def get_residue_grid_probe(pdb_dict, config):
    from watgnn_input_preprocess import get_probe

    mask = pdb_dict["loss_mask_list"]
    if not torch.all((mask == 0) | (mask == 1)):
        raise GridProbeBudgetError("grid_residue requires the original binary atom loss mask")
    original = get_probe(pdb_dict, config=dict(config, probe_mode="grid"))
    chosen = select_residue_probes(original, config.get("grid_probes_per_residue", 4))
    n_atoms = len(pdb_dict["pos_list"])
    keep = torch.cat((torch.arange(n_atoms, device=chosen.device), chosen))
    n_nodes = len(original["pos_list"])

    # Protein indices are unchanged. Remap only surviving atom/probe edges.
    remap = torch.full((n_nodes,), -1, dtype=torch.long, device=keep.device)
    remap[keep] = torch.arange(len(keep), device=keep.device)
    edges = original["probe_link_list"].reshape(-1, 2).to(keep.device)
    edges = remap[edges]
    edges = edges[(edges >= 0).all(dim=1)]
    passthrough = {"entities", "entity_firstres_list", "res_firstatm_list", "merged",
                   "bond_list", "water_pos", "water_cutoff", "mindist"}
    result = {}
    for key, value in original.items():
        if key == "probe_link_list":
            result[key] = edges
        elif key in passthrough:
            result[key] = value
        elif torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == n_nodes:
            result[key] = value.index_select(0, keep.to(value.device))
        elif isinstance(value, list) and len(value) == n_nodes:
            result[key] = [value[index] for index in keep.tolist()]
        else:
            result[key] = value
    return result
