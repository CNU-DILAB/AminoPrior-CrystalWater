from __future__ import annotations

import importlib.util
import math
import os
import sys
import types
from dataclasses import fields

import torch


def torch_unit_vector(vec, eps=1e-8):
    return vec / torch.clamp(torch.linalg.norm(vec, dim=-1, keepdim=True), min=eps)


_MODEL_CLASS_CACHE = {}
_GENERATOR_CACHE = {}


class ProbeBudgetError(ValueError):
    """A matched-grid prior cannot satisfy the original probe budget."""


def _torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _load_external_amino_model(model_py_path):
    model_py_path = os.path.abspath(model_py_path)
    if model_py_path in _MODEL_CLASS_CACHE:
        return _MODEL_CLASS_CACHE[model_py_path]

    package_name = "_watgnn_amino_prior_external"
    utils_name = f"{package_name}.utils"
    utils_module = types.ModuleType(utils_name)
    utils_module.torch_unit_vector = torch_unit_vector
    sys.modules[utils_name] = utils_module

    spec = importlib.util.spec_from_file_location(f"{package_name}.amino_model", model_py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load amino model definition from {model_py_path}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package_name
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    model_config_cls = module.ModelConfig
    model_cls = module.EquivariantWaterGNN
    _MODEL_CLASS_CACHE[model_py_path] = (model_config_cls, model_cls)
    return model_config_cls, model_cls


def _fibonacci_sphere(num_points, device):
    if num_points <= 1:
        return torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    i = torch.arange(num_points, dtype=torch.float32, device=device)
    y = 1.0 - 2.0 * i / float(num_points - 1)
    radius = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = math.pi * (3.0 - math.sqrt(5.0)) * i
    return torch.stack((torch.cos(theta) * radius, y, torch.sin(theta) * radius), dim=-1)


def _unique_in_order(values):
    seen = set()
    ordered = []
    for value in values:
        value = int(value)
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _device_from_config(config):
    device = config.get("amino_prior_device", "auto")
    if device in (None, "", "auto"):
        device = config.get("device", "cpu")
    return torch.device(device)


class AminoPriorProbeGenerator:
    """Build WatGNN probe nodes from a frozen residue-level amino-prior model."""

    def __init__(
        self,
        checkpoint_path,
        model_py_path=None,
        device=None,
        batch_size=128,
        probes_per_residue=4,
        label_cutoff=None,
        count_mode="residue",
    ):
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        if model_py_path is None:
            model_py_path = os.path.join(os.path.dirname(self.checkpoint_path), "amino_model.py")
        self.model_py_path = os.path.abspath(model_py_path)
        self.device = torch.device("cpu" if device is None else device)
        self.batch_size = int(batch_size)
        self.probes_per_residue = int(probes_per_residue)
        if count_mode not in ("residue", "match_grid"):
            raise ValueError(f"Unknown amino-prior count mode: {count_mode}")
        self.count_mode = count_mode

        checkpoint = _torch_load(self.checkpoint_path, map_location="cpu")
        model_config_dict = checkpoint.get("model_config", {})
        self.candidate_config = checkpoint.get("candidate_config", {})
        if not self.candidate_config:
            raise ValueError(
                f"{self.checkpoint_path} does not contain candidate_config; "
                "use an amino_model training checkpoint."
            )

        model_config_cls, model_cls = _load_external_amino_model(self.model_py_path)
        allowed = {field.name for field in fields(model_config_cls)}
        model_config = model_config_cls(**{k: v for k, v in model_config_dict.items() if k in allowed})
        self.model = model_cls(model_config)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.config = self.model.config
        self.label_cutoff = float(
            self.candidate_config.get("coord_target_radius", 2.5)
            if label_cutoff is None
            else label_cutoff
        )
        self._directions = {}

    def _directions_for(self, count):
        if count not in self._directions:
            self._directions[count] = _fibonacci_sphere(count, self.device)
        return self._directions[count]

    def _candidate_coords(self, atom_coords, center, query_count):
        atom_count = atom_coords.shape[0]
        if atom_count == 0:
            coords = torch.zeros((query_count, 3), dtype=torch.float32, device=self.device)
            return coords, torch.zeros(query_count, dtype=torch.float32, device=self.device)

        directions_per_atom = int(self.candidate_config.get("directions_per_atom", 12))
        shell_radii = self.candidate_config.get("shell_radii", (2.4, 2.8, 3.2, 3.8))
        shell_radii = torch.tensor(shell_radii, dtype=torch.float32, device=self.device)
        directions = self._directions_for(directions_per_atom)

        candidates = atom_coords[:, None, None, :] + shell_radii[None, :, None, None] * directions[None, None, :, :]
        candidates = candidates.reshape(-1, 3)

        max_radius = float(self.candidate_config.get("max_radius_from_center", 8.0))
        min_atom_distance = float(self.candidate_config.get("min_atom_distance", 1.45))
        if candidates.numel() > 0:
            keep = torch.linalg.norm(candidates - center.unsqueeze(0), dim=-1) <= max_radius
            d_atom = torch.cdist(candidates.unsqueeze(0), atom_coords.unsqueeze(0)).squeeze(0)
            keep = keep & (d_atom.min(dim=1).values >= min_atom_distance)
            candidates = candidates[keep]

        if candidates.shape[0] == 0:
            fallback_dirs = self._directions_for(max(query_count, 1))
            fallback_radius = shell_radii[min(len(shell_radii) - 1, 1)]
            candidates = center.unsqueeze(0) + fallback_radius * fallback_dirs[:query_count]

        if candidates.shape[0] > query_count:
            idx = torch.linspace(0, candidates.shape[0] - 1, query_count, device=self.device).long()
            candidates = candidates[idx]

        mask = torch.ones(candidates.shape[0], dtype=torch.float32, device=self.device)
        if candidates.shape[0] < query_count:
            pad = torch.zeros((query_count - candidates.shape[0], 3), dtype=candidates.dtype, device=self.device)
            candidates = torch.cat([candidates, pad], dim=0)
            mask = torch.cat([mask, torch.zeros(query_count - mask.shape[0], device=self.device)], dim=0)
        return candidates, mask

    def _residue_center(self, atom_indices, atom_coords, atmname_list):
        for local_idx, atom_idx in enumerate(atom_indices.detach().cpu().tolist()):
            if str(atmname_list[int(atom_idx)]).strip().upper() == "CA":
                return atom_coords[local_idx]
        return atom_coords.mean(dim=0)

    def _residue_inputs(self, pdb_dict):
        pos = pdb_dict["pos_list"].to(self.device).float()
        resno = pdb_dict["resno_list"].detach().cpu()
        res_list = pdb_dict["res_list"].detach().cpu()
        loss_mask = pdb_dict.get("loss_mask_list", torch.ones_like(resno, dtype=torch.float32))
        loss_mask = loss_mask.detach().cpu().float()
        atmname_list = pdb_dict.get("atmname_list", [""] * int(pos.shape[0]))
        residue_ids = _unique_in_order(resno.tolist())

        max_atoms = int(self.config.max_atoms)
        query_count = int(self.candidate_config.get("num_candidates", 128))

        atom_coords_rows = []
        atom_mask_rows = []
        aa_type_rows = []
        candidate_rows = []
        candidate_mask_rows = []
        residue_atom_indices = []
        residue_anchor_indices = []
        residue_probe_counts = []
        if self.count_mode == "match_grid":
            if "loss_mask_list" not in pdb_dict or "grid_diff" not in pdb_dict:
                raise ProbeBudgetError("match_grid requires the original loss_mask_list and grid_diff")
            if not torch.all((loss_mask == 0) | (loss_mask == 1)):
                raise ProbeBudgetError("match_grid requires a binary original probe-atom mask")
            probes_per_atom = int(pdb_dict["grid_diff"].shape[1])
            if probes_per_atom < 1:
                raise ProbeBudgetError("Original grid has no probe positions")

        for residue_id in residue_ids:
            atom_indices_cpu = torch.nonzero(resno == residue_id, as_tuple=False).flatten()
            if atom_indices_cpu.numel() == 0:
                continue
            anchor_indices_cpu = atom_indices_cpu[loss_mask[atom_indices_cpu] > 0.5]
            if self.count_mode == "match_grid":
                probe_count = int(anchor_indices_cpu.numel()) * probes_per_atom
                if probe_count == 0:
                    continue
            else:
                probe_count = self.probes_per_residue
                if anchor_indices_cpu.numel() == 0:
                    anchor_indices_cpu = atom_indices_cpu
            atom_indices = atom_indices_cpu.to(self.device).long()
            coords = pos[atom_indices]
            center = self._residue_center(atom_indices, coords, atmname_list)
            if coords.shape[0] > max_atoms:
                nearest = torch.argsort(torch.linalg.norm(coords - center.unsqueeze(0), dim=-1))[:max_atoms]
                model_coords = coords[nearest]
            else:
                model_coords = coords

            atom_coords = torch.zeros((max_atoms, 3), dtype=torch.float32, device=self.device)
            atom_mask = torch.zeros(max_atoms, dtype=torch.float32, device=self.device)
            atom_coords[: model_coords.shape[0]] = model_coords
            atom_mask[: model_coords.shape[0]] = 1.0

            candidates, candidate_mask = self._candidate_coords(coords, center, query_count)
            aa_type = int(torch.clamp(res_list[atom_indices_cpu[0]].long(), 0, self.config.aa_vocab_size - 1).item())

            atom_coords_rows.append(atom_coords)
            atom_mask_rows.append(atom_mask)
            aa_type_rows.append(aa_type)
            candidate_rows.append(candidates)
            candidate_mask_rows.append(candidate_mask)
            residue_atom_indices.append(atom_indices_cpu.long())
            residue_anchor_indices.append(anchor_indices_cpu.long())
            residue_probe_counts.append(probe_count)

        if not atom_coords_rows:
            return None

        return {
            "atom_coords": torch.stack(atom_coords_rows),
            "atom_mask": torch.stack(atom_mask_rows),
            "aa_type": torch.tensor(aa_type_rows, dtype=torch.long, device=self.device),
            "candidate_coords": torch.stack(candidate_rows),
            "candidate_mask": torch.stack(candidate_mask_rows),
            "residue_atom_indices": residue_atom_indices,
            "residue_anchor_indices": residue_anchor_indices,
            "residue_probe_counts": residue_probe_counts,
        }

    def _empty_probe_data(self):
        return {
            "anchor_index": torch.empty((0,), dtype=torch.long),
            "pos": torch.empty((0, 3), dtype=torch.float32),
            "score": torch.empty((0,), dtype=torch.float32),
            "n_water": torch.empty((0, 1), dtype=torch.float32),
            "n_water_int": torch.empty((0, 1), dtype=torch.int64),
            "neigh_water_diff": torch.empty((0, 1, 3), dtype=torch.float32),
        }

    @torch.inference_mode()
    def generate_probe_data(self, pdb_dict):
        if self.count_mode == "residue" and self.probes_per_residue <= 0:
            return self._empty_probe_data()

        inputs = self._residue_inputs(pdb_dict)
        if inputs is None:
            return self._empty_probe_data()

        all_probe_pos = []
        all_probe_scores = []
        all_anchor_indices = []
        pos = pdb_dict["pos_list"].to(self.device).float()

        residue_count = int(inputs["aa_type"].shape[0])
        for start in range(0, residue_count, self.batch_size):
            stop = min(start + self.batch_size, residue_count)
            outputs = self.model(
                inputs["atom_coords"][start:stop],
                inputs["atom_mask"][start:stop],
                inputs["aa_type"][start:stop],
                inputs["candidate_coords"][start:stop],
                inputs["candidate_mask"][start:stop],
            )
            scores = torch.sigmoid(outputs["logits"])
            scores = scores.masked_fill(inputs["candidate_mask"][start:stop] <= 0.5, -1.0)
            budgets = inputs["residue_probe_counts"][start:stop]
            if self.count_mode == "match_grid" and max(budgets) > scores.shape[1]:
                raise ProbeBudgetError(
                    f"match_grid needs up to {max(budgets)} probes per residue, but the amino model "
                    f"has only {scores.shape[1]} query slots; refusing to truncate or duplicate probes"
                )
            topk = min(max(budgets), scores.shape[1])
            vals, idx = torch.topk(scores, k=topk, dim=1)
            batch_ids = torch.arange(stop - start, device=self.device)[:, None]
            chosen = outputs["coords"][batch_ids, idx]

            for row in range(stop - start):
                count = budgets[row] if self.count_mode == "match_grid" else topk
                row_scores = vals[row, :count]
                row_pos = chosen[row, :count]
                valid = (row_scores > -0.5) & torch.isfinite(row_scores) & torch.isfinite(row_pos).all(dim=1)
                if self.count_mode == "match_grid" and int(valid.sum()) != count:
                    raise ProbeBudgetError(
                        f"match_grid needs {count} valid predictions for residue row {start + row}, "
                        f"but only {int(valid.sum())} survived query masking/finite checks"
                    )
                if not bool(valid.any()):
                    continue
                probe_pos = row_pos[valid]
                probe_scores = row_scores[valid]
                anchor_indices_cpu = inputs["residue_anchor_indices"][start + row]
                anchor_indices = anchor_indices_cpu.to(self.device).long()
                anchor_coords = pos[anchor_indices]
                nearest = torch.cdist(probe_pos.unsqueeze(0), anchor_coords.unsqueeze(0)).squeeze(0).argmin(dim=1)
                all_probe_pos.append(probe_pos)
                all_probe_scores.append(probe_scores)
                all_anchor_indices.append(anchor_indices[nearest].detach().cpu())

        if not all_probe_pos:
            return self._empty_probe_data()

        probe_pos = torch.cat(all_probe_pos, dim=0)
        probe_scores = torch.cat(all_probe_scores, dim=0)
        anchor_index = torch.cat(all_anchor_indices, dim=0).long()

        finite = torch.isfinite(probe_pos).all(dim=1) & torch.isfinite(probe_scores)
        probe_pos = probe_pos[finite]
        probe_scores = probe_scores[finite]
        anchor_index = anchor_index[finite.detach().cpu()]
        if self.count_mode == "match_grid":
            expected = int(pdb_dict["loss_mask_list"].sum()) * int(pdb_dict["grid_diff"].shape[1])
            if len(probe_pos) != expected:
                raise ProbeBudgetError(f"Original grid requires {expected} probes, amino-prior produced {len(probe_pos)}")
        if probe_pos.shape[0] == 0:
            return self._empty_probe_data()

        water_pos = pdb_dict["water_pos"].to(self.device).float()
        n_probe = probe_pos.shape[0]
        labels = torch.zeros((n_probe,), dtype=torch.float32, device=self.device)
        target_diff = torch.zeros((n_probe, 3), dtype=torch.float32, device=self.device)
        if water_pos.numel() > 0:
            distances = torch.cdist(probe_pos.unsqueeze(0), water_pos.unsqueeze(0)).squeeze(0)
            nearest_dist, nearest_idx = distances.min(dim=1)
            positives = nearest_dist <= self.label_cutoff
            labels[positives] = 1.0
            target_diff[positives] = water_pos[nearest_idx[positives]] - probe_pos[positives]

        labels_int = labels.to(torch.int64)
        return {
            "anchor_index": anchor_index.detach().cpu(),
            "pos": probe_pos.detach().cpu().float(),
            "score": probe_scores.detach().cpu().float(),
            "n_water": labels.detach().cpu().float().unsqueeze(1),
            "n_water_int": labels_int.detach().cpu().long().unsqueeze(1),
            "neigh_water_diff": target_diff.detach().cpu().float().unsqueeze(1),
        }


def get_amino_prior_generator(config):
    checkpoint_path = config.get("amino_model_path") or config.get("amino_prior_model_path")
    if not checkpoint_path:
        raise ValueError("amino_prior probe mode requires --amino-model-path.")
    model_py_path = config.get("amino_model_py") or config.get("amino_prior_model_py")
    device = _device_from_config(config)
    batch_size = int(config.get("amino_prior_batch_size", 128))
    probes_per_residue = int(config.get("amino_prior_probes_per_residue", 4))
    # Legacy checkpoint configs have no count mode and retain residue-level quotas.
    count_mode = config.get("amino_prior_count_mode", "residue")
    label_cutoff = config.get("amino_prior_label_cutoff", None)
    if label_cutoff is not None:
        label_cutoff = float(label_cutoff)

    key = (
        os.path.abspath(str(checkpoint_path)),
        os.path.abspath(str(model_py_path)) if model_py_path else None,
        str(device),
        batch_size,
        probes_per_residue,
        label_cutoff,
        count_mode,
    )
    if key not in _GENERATOR_CACHE:
        _GENERATOR_CACHE[key] = AminoPriorProbeGenerator(
            checkpoint_path=checkpoint_path,
            model_py_path=model_py_path,
            device=device,
            batch_size=batch_size,
            probes_per_residue=probes_per_residue,
            label_cutoff=label_cutoff,
            count_mode=count_mode,
        )
    return _GENERATOR_CACHE[key]


def build_amino_prior_probe_data(pdb_dict, config):
    generator = get_amino_prior_generator(config)
    return generator.generate_probe_data(pdb_dict)
