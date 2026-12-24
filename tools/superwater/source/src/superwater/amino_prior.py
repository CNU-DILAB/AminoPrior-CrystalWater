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


def _load_external_amino_model(model_py_path):
    model_py_path = os.path.abspath(model_py_path)
    if model_py_path in _MODEL_CLASS_CACHE:
        return _MODEL_CLASS_CACHE[model_py_path]

    package_name = "_superwater_amino_prior_external"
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
        return torch.tensor([[1.0, 0.0, 0.0]], device=device)
    i = torch.arange(num_points, dtype=torch.float32, device=device)
    y = 1.0 - 2.0 * i / (num_points - 1)
    radius = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = math.pi * (3.0 - math.sqrt(5.0)) * i
    return torch.stack((torch.cos(theta) * radius, y, torch.sin(theta) * radius), dim=-1)


class AminoPriorGenerator:
    """Generate SuperWater initial water candidates with a residue-level model."""

    def __init__(self, checkpoint_path, model_py_path=None, device=None, batch_size=256):
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        if model_py_path is None:
            model_py_path = os.path.join(os.path.dirname(self.checkpoint_path), "amino_model.py")
        self.model_py_path = os.path.abspath(model_py_path)
        self.device = torch.device("cpu" if device is None else device)
        self.batch_size = int(batch_size)

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        model_config_dict = checkpoint.get("model_config", {})
        self.candidate_config = checkpoint.get("candidate_config", {})

        model_config_cls, model_cls = _load_external_amino_model(self.model_py_path)
        allowed = {field.name for field in fields(model_config_cls)}
        model_config = model_config_cls(**{k: v for k, v in model_config_dict.items() if k in allowed})
        self.model = model_cls(model_config)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device).eval()
        self.config = self.model.config
        self._directions = {}

    def _directions_for(self, count):
        if count not in self._directions:
            self._directions[count] = _fibonacci_sphere(count, self.device)
        return self._directions[count]

    def _candidate_coords(self, atom_coords, center, query_count):
        atom_count = atom_coords.shape[0]
        if atom_count == 0:
            return torch.zeros((query_count, 3), device=self.device), torch.zeros(query_count, device=self.device)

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

    def _residue_inputs(self, complex_graph):
        atom_pos = complex_graph["atom"].pos.to(self.device).float()
        atom_res_edge = complex_graph["atom", "atom_rec_contact", "receptor"].edge_index
        atom_indices = atom_res_edge[0].long()
        residue_indices = atom_res_edge[1].long()
        residue_count = int(complex_graph["receptor"].pos.shape[0])
        max_atoms = int(self.config.max_atoms)
        query_count = int(self.candidate_config.get("num_candidates", 128))

        all_atom_coords, all_atom_masks, all_aa_types = [], [], []
        all_candidate_coords, all_candidate_masks = [], []
        receptor_pos = complex_graph["receptor"].pos.to(self.device).float()
        receptor_x = complex_graph["receptor"].x

        for residue_idx in range(residue_count):
            selected_atoms = atom_indices[residue_indices == residue_idx]
            coords = atom_pos[selected_atoms]
            center = receptor_pos[residue_idx]
            if coords.shape[0] > max_atoms:
                nearest = torch.argsort(torch.linalg.norm(coords - center.unsqueeze(0), dim=-1))[:max_atoms]
                coords = coords[nearest]

            atom_coords = torch.zeros((max_atoms, 3), dtype=torch.float32, device=self.device)
            atom_mask = torch.zeros(max_atoms, dtype=torch.float32, device=self.device)
            if coords.shape[0] > 0:
                atom_coords[: coords.shape[0]] = coords
                atom_mask[: coords.shape[0]] = 1.0

            candidates, candidate_mask = self._candidate_coords(coords, center, query_count)
            aa_type = int(receptor_x[residue_idx, 0].item())

            all_atom_coords.append(atom_coords)
            all_atom_masks.append(atom_mask)
            all_aa_types.append(aa_type)
            all_candidate_coords.append(candidates)
            all_candidate_masks.append(candidate_mask)

        return (
            torch.stack(all_atom_coords),
            torch.stack(all_atom_masks),
            torch.tensor(all_aa_types, dtype=torch.long, device=self.device),
            torch.stack(all_candidate_coords),
            torch.stack(all_candidate_masks),
        )

    @torch.inference_mode()
    def generate(self, complex_graph, water_num, tr_sigma_max):
        residue_count = int(complex_graph["receptor"].pos.shape[0])
        if residue_count == 0:
            return torch.normal(mean=0, std=tr_sigma_max, size=(water_num, 3))

        per_residue = max(1, int(math.ceil(float(water_num) / float(residue_count))))
        atom_coords, atom_mask, aa_type, candidate_coords, candidate_mask = self._residue_inputs(complex_graph)

        selected_coords, selected_scores = [], []
        for start in range(0, residue_count, self.batch_size):
            stop = min(start + self.batch_size, residue_count)
            outputs = self.model(
                atom_coords[start:stop],
                atom_mask[start:stop],
                aa_type[start:stop],
                candidate_coords[start:stop],
                candidate_mask[start:stop],
            )
            logits = outputs["logits"]
            coords = outputs["coords"]
            scores = torch.sigmoid(logits).masked_fill(candidate_mask[start:stop] <= 0.5, -1.0)
            topk = min(per_residue, scores.shape[1])
            vals, idx = torch.topk(scores, k=topk, dim=1)
            batch_ids = torch.arange(stop - start, device=self.device)[:, None]
            chosen = coords[batch_ids, idx]
            valid = vals > -0.5
            selected_coords.append(chosen[valid])
            selected_scores.append(vals[valid])

        if selected_coords:
            coords = torch.cat(selected_coords, dim=0)
            scores = torch.cat(selected_scores, dim=0)
            finite = torch.isfinite(coords).all(dim=1)
            coords, scores = coords[finite], scores[finite]
        else:
            coords = torch.empty((0, 3), dtype=torch.float32, device=self.device)
            scores = torch.empty((0,), dtype=torch.float32, device=self.device)

        if coords.shape[0] > water_num:
            keep = torch.topk(scores, k=water_num).indices
            coords = coords[keep]

        if coords.shape[0] < water_num:
            pad = torch.normal(mean=0, std=tr_sigma_max, size=(water_num - coords.shape[0], 3), device=self.device)
            coords = torch.cat([coords, pad], dim=0)

        return coords[:water_num].detach().cpu()
