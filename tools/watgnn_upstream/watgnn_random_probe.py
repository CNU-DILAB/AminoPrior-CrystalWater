"""Protein-shape-agnostic random probes for WatGNN (probe_mode="random_gaussian").

Probes are drawn from an isotropic Gaussian centred on the protein centroid, as SuperWater's
random start (fixed sigma) or WaterFlow's ``scaled_gaussian`` prior (sigma = std of the centred
protein coordinates). WatGNN connects each probe to exactly one protein atom, so every probe is
attached to its nearest loss-eligible atom and stored as a per-atom offset. The offsets then follow
the upstream crop / rotation / partition code exactly like the original ``grid_diff`` offsets, and
a probe is used wherever its anchor atom is inside the loss region.

Neither the sampling nor the anchoring reads the water coordinates; waters are used for labels only.
"""
from __future__ import annotations

import zlib

import torch

KEY = "random_probe_diff"


def structure_generator(name, seed=0):
    """Deterministic per-structure generator for evaluation."""
    generator = torch.Generator()
    generator.manual_seed((zlib.crc32(str(name).encode()) + 1000003 * int(seed)) % (2**63 - 1))
    return generator


def attach_random_probes(pdb_dict, config, generator=None):
    """Sample probes for the whole structure and store them as (n_atom, K, 3) offsets (NaN = unused).

    Must be called on the full structure, before cropping or partitioning.
    """
    pos = pdb_dict["pos_list"].detach().cpu().float()
    n_atm = int(pos.shape[0])
    per_residue = int(config.get("random_probes_per_residue", 4))
    if per_residue < 1:
        raise ValueError("random_probes_per_residue must be positive")
    eligible = torch.nonzero(pdb_dict["loss_mask_list"].detach().cpu() > 0.5, as_tuple=False).flatten()
    count = per_residue * int(torch.unique(pdb_dict["resno_list"]).numel())
    if n_atm == 0 or eligible.numel() == 0 or count == 0:
        pdb_dict[KEY] = torch.full((n_atm, 1, 3), float("nan"))
        return pdb_dict
    center = pos.mean(dim=0)
    sigma = config.get("random_probe_sigma")
    sigma = float((pos - center).std()) if sigma in (None, 0, 0.0) else float(sigma)
    probes = center + sigma * torch.randn((count, 3), generator=generator)
    anchor = eligible[torch.cdist(probes, pos[eligible]).argmin(dim=1)]
    order = torch.argsort(anchor, stable=True)
    anchor = anchor[order]
    counts = torch.bincount(anchor, minlength=n_atm)
    slot = torch.arange(count) - (torch.cumsum(counts, 0) - counts)[anchor]
    diff = torch.full((n_atm, max(1, int(counts.max())), 3), float("nan"))
    diff[anchor, slot] = probes[order] - pos[anchor]
    pdb_dict[KEY] = diff
    return pdb_dict


def build_random_probe_data(pdb_dict, config):
    """Probes owned by this (possibly cropped / partitioned / merged) fragment, with labels."""
    if KEY not in pdb_dict:
        raise ValueError("random_gaussian probe mode requires attach_random_probes() on the full structure")
    pos = pdb_dict["pos_list"].detach().cpu().float()
    diff = pdb_dict[KEY].detach().cpu().float()
    if diff.shape[0] != pos.shape[0]:
        raise ValueError("random probe offsets and atoms disagree")
    owned = torch.isfinite(diff).all(dim=-1) & (pdb_dict["loss_mask_list"].detach().cpu() > 0.5)[:, None]
    anchor_index, slot = torch.nonzero(owned, as_tuple=True)
    probe_pos = pos[anchor_index] + diff[anchor_index, slot]
    n_probe = int(probe_pos.shape[0])
    labels = torch.zeros((n_probe,), dtype=torch.float32)
    target_diff = torch.zeros((n_probe, 3), dtype=torch.float32)
    water_pos = pdb_dict["water_pos"].detach().cpu().float()
    if n_probe > 0 and water_pos.numel() > 0:
        nearest_dist, nearest_idx = torch.cdist(probe_pos, water_pos).min(dim=1)
        positives = nearest_dist <= float(config.get("random_probe_label_cutoff", 2.5))
        labels[positives] = 1.0
        target_diff[positives] = water_pos[nearest_idx[positives]] - probe_pos[positives]
    return {
        "anchor_index": anchor_index.long(),
        "pos": probe_pos,
        "score": torch.zeros((n_probe,), dtype=torch.float32),
        "n_water": labels.unsqueeze(1),
        "n_water_int": labels.long().unsqueeze(1),
        "neigh_water_diff": target_diff.unsqueeze(1),
    }
