from __future__ import annotations

import math
import random
import glob
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set Python, NumPy and Torch RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_rotation_matrix(rng: np.random.Generator | None = None) -> np.ndarray:
    """Uniform random 3D rotation matrix as float32."""
    rng = np.random.default_rng() if rng is None else rng
    q = rng.normal(size=4)
    q = q / (np.linalg.norm(q) + 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def apply_rotation(coords: np.ndarray, rot: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """Rotate coordinates around center."""
    if center is None:
        center = coords.mean(axis=0, keepdims=True)
    return ((coords - center) @ rot.T) + center


def unit_vector(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


def torch_unit_vector(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=eps)


def as_path_list(path_or_dir: str | Path | Sequence[str | Path]) -> List[Path]:
    """Resolve a file, directory, glob, text list, or explicit sequence.

    Directory inputs are recursive so a data root
    picks up both direct records and nested shard files.
    """
    if isinstance(path_or_dir, (list, tuple)):
        return [Path(p) for p in path_or_dir]
    text = str(path_or_dir)
    if any(ch in text for ch in "*?["):
        return sorted(Path(p) for p in glob.glob(text, recursive=True) if Path(p).suffix.lower() == ".npz")
    path = Path(text)
    if path.is_dir():
        return sorted(path.rglob("*.npz"))
    if path.suffix.lower() == ".txt":
        lines = [ln.strip() for ln in path.read_text().splitlines()]
        return [Path(ln) for ln in lines if ln and not ln.startswith("#")]
    return [path]


def fibonacci_sphere(n: int) -> np.ndarray:
    """Nearly uniform directions on a unit sphere."""
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    out = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (2.0 * i) / max(n - 1, 1)
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        out.append([math.cos(theta) * radius, y, math.sin(theta) * radius])
    return np.asarray(out, dtype=np.float32)


def pairwise_distances_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12).astype(np.float32)


def masked_mean_np(x: np.ndarray, mask: np.ndarray, axis: int = 0) -> np.ndarray:
    mask_f = mask.astype(np.float32)
    while mask_f.ndim < x.ndim:
        mask_f = np.expand_dims(mask_f, -1)
    denom = np.maximum(mask_f.sum(axis=axis), 1.0)
    return (x * mask_f).sum(axis=axis) / denom
