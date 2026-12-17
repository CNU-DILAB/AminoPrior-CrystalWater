"""Frozen residue prior plugged into the official FlowMatcher sampling hook."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import logging
import math
import sys
import tempfile
import types
from collections import OrderedDict
from dataclasses import fields
from pathlib import Path

import torch

from .common import DEFAULT_AMINO_CACHE_SIZE, sha256

logger = logging.getLogger(__name__)

AA_ORDER = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
AA_ALIASES = {"MSE": "MET", "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HIZ": "HIS",
              "CYX": "CYS", "CYM": "CYS", "CYT": "CYS", "TPO": "THR", "SEP": "SER",
              "PTR": "TYR", "ASQ": "ASN", "GLM": "GLN", "GLV": "GLU", "GLZ": "GLU", "TYS": "TYR"}


def load_amino_model(model_py: Path, checkpoint: Path, device):
    name = "_waterflow_frozen_amino"
    utils = types.ModuleType(f"{name}.utils")
    utils.torch_unit_vector = lambda v, eps=1e-8: v / v.norm(dim=-1, keepdim=True).clamp(min=eps)
    sys.modules[utils.__name__] = utils
    spec = importlib.util.spec_from_file_location(f"{name}.model", model_py)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    allowed = {f.name for f in fields(module.ModelConfig)}
    config = module.ModelConfig(**{k: v for k, v in state.get("model_config", {}).items() if k in allowed})
    model = module.EquivariantWaterGNN(config)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, state.get("candidate_config", {})


class FrozenAminoPrior:
    def __init__(self, structures: Path, checkpoint: Path, model_py: Path,
                 device: str = "cpu", batch_size: int = 128,
                 cache_size: int = DEFAULT_AMINO_CACHE_SIZE, cache_dir: Path | None = None):
        if batch_size < 1 or cache_size < 0:
            raise ValueError("Invalid amino prior batch/cache size")
        self.structures = structures
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.model, self.candidate_config = load_amino_model(model_py, checkpoint, self.device)
        self.device = next(self.model.parameters()).device
        self.cache = OrderedDict()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.memory_hits = self.disk_hits = self.cache_misses = 0
        self.cache_namespace = {
            "format_version": 1, "checkpoint_sha256": sha256(checkpoint),
            "model_definition_sha256": sha256(model_py), "prior_code_sha256": sha256(Path(__file__)),
            "device": str(self.device), "batch_size": batch_size, "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "matmul_precision": torch.get_float32_matmul_precision(),
        }
        if self.device.type == "cuda":
            self.cache_namespace["gpu_name"] = torch.cuda.get_device_name(self.device)
        else:
            self.cache_namespace["cpu_threads"] = torch.get_num_threads()
        self.namespace_hash = hashlib.sha256(json.dumps(self.cache_namespace, sort_keys=True).encode()).hexdigest()

    def cache_info(self):
        return {"device": str(self.device), "memory_hits": self.memory_hits, "disk_hits": self.disk_hits,
                "computed_pools": self.cache_misses, "memory_entries": len(self.cache)}

    def _remember(self, key, pool):
        if self.cache_size:
            self.cache[key] = pool
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    def _load_cached_pool(self, path, specification):
        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            pool = payload["pool"]
            if (payload["specification"] != specification or not isinstance(pool, torch.Tensor)
                    or pool.ndim != 2 or pool.shape[1] != 3 or pool.dtype != torch.float32
                    or not torch.isfinite(pool).all()):
                raise ValueError("Invalid frozen prior cache contents")
            return pool.detach()
        except Exception as exc:
            logger.warning("Recomputing unreadable amino-prior cache %s: %s", path, exc)
            return None

    def _save_cached_pool(self, path, specification, pool):
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Independent writers can populate the same immutable entry safely.
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pool-", suffix=".tmp", delete=False) as f:
                temporary = Path(f.name)
                torch.save({"specification": specification, "pool": pool}, f)
            temporary.replace(path)
        except (OSError, RuntimeError) as exc:
            logger.warning("Could not persist amino-prior cache %s; retaining the RAM pool: %s", path, exc)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _queries(self, atoms, center):
        cfg = self.candidate_config
        count = int(cfg.get("num_candidates", 128))
        n = int(cfg.get("directions_per_atom", 12))
        index = torch.arange(n, device=self.device, dtype=torch.float32)
        y = 1 - 2 * index / max(1, n - 1)
        radius = (1 - y.square()).clamp(min=0).sqrt()
        theta = math.pi * (3 - math.sqrt(5)) * index
        directions = torch.stack((theta.cos() * radius, y, theta.sin() * radius), -1)
        shells = torch.tensor(cfg.get("shell_radii", (2.4, 2.8, 3.2, 3.8)), device=self.device)
        candidates = (atoms[:, None, None] + shells[None, :, None, None] * directions[None, None]).reshape(-1, 3)
        keep = (candidates - center).norm(dim=-1) <= float(cfg.get("max_radius_from_center", 8.0))
        keep &= torch.cdist(candidates, atoms).min(dim=1).values >= float(cfg.get("min_atom_distance", 1.45))
        candidates = candidates[keep]
        if len(candidates) > count:
            candidates = candidates[torch.linspace(0, len(candidates) - 1, count, device=self.device).long()]
        coords = torch.zeros((count, 3), device=self.device)
        mask = torch.zeros(count, device=self.device)
        coords[:len(candidates)] = candidates
        mask[:len(candidates)] = 1
        return coords, mask

    @torch.no_grad()
    def _pool(self, key: str, per_residue: int):
        sid = key.removesuffix("_final")
        structure = self.structures / sid / f"{sid}_final.pdb"
        structure_hash = sha256(structure)
        cache_key = (key, per_residue, structure_hash)
        if cache_key in self.cache:
            self.memory_hits += 1
            self.cache.move_to_end(cache_key)
            return self.cache[cache_key]
        specification = {"namespace": self.cache_namespace, "sample": key,
                         "structure_sha256": structure_hash, "per_residue": per_residue}
        path = None
        if self.cache_dir is not None:
            digest = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
            path = self.cache_dir / self.namespace_hash / f"{digest}.pt"
            pool = self._load_cached_pool(path, specification)
            if pool is not None:
                self.disk_hits += 1
                self._remember(cache_key, pool)
                return pool
        self.cache_misses += 1
        pool = self._compute_pool(structure, per_residue)
        self._remember(cache_key, pool)
        if path is not None:
            self._save_cached_pool(path, specification, pool)
        return pool

    @torch.no_grad()
    def _compute_pool(self, structure: Path, per_residue: int):
        import biotite.structure as bts
        from src.dataset import parse_asu_with_biotite

        atoms, _, _ = parse_asu_with_biotite(structure)
        origin = torch.as_tensor(atoms.coord, device=self.device).mean(dim=0)
        packed = []
        max_atoms = self.model.config.max_atoms
        for residue in bts.residue_iter(atoms):
            name = str(residue.res_name[0]).upper()
            name = AA_ALIASES.get(name, name)
            if name not in AA_ORDER:
                continue
            coords = torch.tensor(residue.coord, dtype=torch.float32, device=self.device) - origin
            ca = [i for i, atom_name in enumerate(residue.atom_name) if str(atom_name).strip() == "CA"]
            center = coords[ca[0]] if ca else coords.mean(dim=0)
            if len(coords) > max_atoms:
                coords = coords[(coords - center).norm(dim=-1).argsort()[:max_atoms]]
            padded = torch.zeros((max_atoms, 3), device=self.device)
            atom_mask = torch.zeros(max_atoms, device=self.device)
            padded[:len(coords)] = coords
            atom_mask[:len(coords)] = 1
            queries, query_mask = self._queries(coords, center)
            packed.append((padded, atom_mask, AA_ORDER.index(name), queries, query_mask))
        pools = []
        for start in range(0, len(packed), self.batch_size):
            chunk = packed[start:start + self.batch_size]
            xyz, mask, aa, queries, query_mask = zip(*chunk)
            query_mask = torch.stack(query_mask)
            out = self.model(torch.stack(xyz), torch.stack(mask), torch.tensor(aa, device=self.device),
                             torch.stack(queries), query_mask)
            scores = out["logits"].sigmoid().masked_fill(query_mask < 0.5, -1)
            vals, idx = scores.topk(min(per_residue, scores.shape[1]), dim=1)
            selected = out["coords"].gather(1, idx[..., None].expand(-1, -1, 3))
            valid = (vals >= 0) & torch.isfinite(selected).all(dim=-1)
            pools.append(selected[valid].detach().cpu())
        pool = torch.cat(pools) if pools else torch.empty((0, 3))
        return pool

    @torch.no_grad()
    def sample(self, batch_data, batch_w, device, fallback, generator=None):
        keys = batch_data.pdb_id
        keys = [keys] if isinstance(keys, str) else list(keys)
        result = fallback.clone()
        counts = torch.bincount(batch_w, minlength=len(keys)).tolist()
        for graph_index, (key, count) in enumerate(zip(keys, counts)):
            if not count:
                continue
            # ASU residues determine only the allocation; no native water positions
            # or labels enter the frozen model. The official caller sets the count.
            protein = batch_data["protein"]
            graph_mask = protein.batch == graph_index
            if "is_mate" in protein:
                graph_mask &= ~protein.is_mate
            if "is_ligand" in protein:
                graph_mask &= ~protein.is_ligand
            n_res = len(protein.residue_index[graph_mask].unique())
            per_residue = max(1, math.ceil(count / max(n_res, 1)))
            pool = self._pool(str(key), per_residue).to(device=device, dtype=fallback.dtype)
            n_keep = min(count, len(pool))
            if n_keep:
                indices = torch.randperm(len(pool), device=device, generator=generator)[:n_keep]
                destinations = torch.nonzero(batch_w == graph_index, as_tuple=False).flatten()[:n_keep]
                result[destinations] = pool[indices]
        return result.detach()


def install_prior(config: dict):
    """Replace only the sampling hook in this interpreter, leaving vendor files intact."""
    from src import flow

    if config.get("proposal_mode", "original") == "original":
        return flow.FlowMatcher
    prior = FrozenAminoPrior(
        Path(config["base_pdb_dir"]), Path(config["amino_model_path"]), Path(config["amino_model_py"]),
        config.get("amino_prior_device", "cuda"), int(config.get("amino_batch_size", 128)),
        int(config.get("amino_cache_size", DEFAULT_AMINO_CACHE_SIZE)),
        Path(config["amino_cache_dir"]) if config.get("amino_disk_cache", True) and config.get("amino_cache_dir") else None)
    print(f"Frozen amino prior: device={prior.device}, residue_batch={prior.batch_size}, "
          f"RAM cache={prior.cache_size}, disk cache={prior.cache_dir}", flush=True)
    original_class = flow.FlowMatcher

    class AminoPriorFlowMatcher(original_class):
        frozen_amino_prior = prior

        def _sample_waters(self, batch_data, batch_w, device, generator=None):
            fallback = super()._sample_waters(batch_data, batch_w, device, generator)
            return prior.sample(batch_data, batch_w, device, fallback, generator)

    flow.FlowMatcher = AminoPriorFlowMatcher
    return AminoPriorFlowMatcher
