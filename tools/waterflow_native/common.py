from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

# ROOT is the tools/ folder (model code, amino prior, metrics). Data and run
# outputs live one level up, in the repository folder.
ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "waterflow" / "WaterFlow-main"
DEFAULT_DATA = ROOT.parent / "data" / "prepared"
DEFAULT_PREPARED = ROOT.parent / "outputs" / "waterflow_data"
DEFAULT_AMINO_CACHE_SIZE = 4096
MODELS = ("original", "amino_prior")
WATER_NAMES = {"HOH", "WAT", "H2O", "DOD"}
OXYGEN_NAMES = {"O", "OW", "OH2", "OD"}


def normalize_cache_environment() -> None:
    legacy = os.environ.pop("TRANSFORMERS_CACHE", None)
    if legacy:
        os.environ.setdefault("HF_HUB_CACHE", legacy)


def upstream_path() -> Path:
    if not (UPSTREAM / "src" / "flow.py").is_file():
        raise FileNotFoundError(f"Extract WaterFlow-main.zip under {UPSTREAM.parent}")
    sys.path.insert(0, str(UPSTREAM))
    return UPSTREAM


def read_ids(path: Path) -> list[str]:
    ids = [s.strip() for s in path.read_text().splitlines() if s.strip() and not s.startswith("#")]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample IDs in {path}")
    if any(not re.fullmatch(r"[A-Za-z0-9_\-]+", sid) for sid in ids):
        raise ValueError(f"Unsafe sample ID in {path}")
    return ids


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")
    temp.replace(path)


def water_records(path: Path, bcut: float | None = None) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if line[17:20].strip().upper() not in WATER_NAMES:
            continue
        if line[12:16].strip().upper() not in OXYGEN_NAMES:
            continue
        xyz = tuple(float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54)))
        if not all(math.isfinite(x) for x in xyz):
            raise ValueError(f"Non-finite water coordinates in {path}")
        if bcut is not None and float(line[60:66]) >= bcut:
            continue
        out.append(line)
    return out


def xyz_records(records: list[str]):
    import numpy as np

    return np.asarray([[float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54))]
                       for line in records], dtype=np.float32).reshape(-1, 3)


def water_pdb(coords, scores=None) -> str:
    lines = []
    for i, coord in enumerate(coords, 1):
        if i > 9999:
            raise ValueError("PDB water residue limit exceeded; use mmCIF for this structure")
        score = 0.0 if scores is None else float(scores[i - 1]) * 100.0
        x, y, z = map(float, coord)
        if not all(math.isfinite(v) and -999.999 <= v <= 9999.999 for v in (x, y, z)):
            raise ValueError("Coordinate is non-finite or outside PDB field limits")
        lines.append(f"HETATM{i:5d}  O   HOH W{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                     f"{1.0:6.2f}{score:6.2f}           O  \n")
    return "".join(lines) + "END\n"


def prepared_protocol(prepared: Path) -> dict:
    return json.loads((prepared / "protocol.json").read_text())


def check_device(device: str) -> None:
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Set DEVICE=cpu explicitly for a CPU run.")
