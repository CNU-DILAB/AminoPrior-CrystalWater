#!/usr/bin/env python3
"""Summarize WatGNN native-PDB predictions with the shared water metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOOLS_ROOT = Path(__file__).resolve().parents[1]
METRICS_ROOT = TOOLS_ROOT / "common_metrics"
if str(METRICS_ROOT) not in sys.path:
    sys.path.insert(0, str(METRICS_ROOT))

from water_metrics.metrics import finalize_metric_totals, gwcnn_compatible_metrics, init_metric_totals, update_metric_totals


WATER_RESNAMES = {"HOH", "WAT", "H2O", "DOD"}
WATER_ATOMS = {"O", "OW", "OH2", "OD"}


def coords_from_pdb(path: Path, reference: bool = False, bcut: float = 40.0) -> np.ndarray:
    coords = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if reference:
            if line[17:20].strip().upper() not in WATER_RESNAMES:
                continue
            if line[12:16].strip().upper() not in WATER_ATOMS:
                continue
            try:
                if float(line[60:66]) >= bcut:
                    continue
            except ValueError:
                continue
        try:
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue
    return np.asarray(coords, dtype=np.float32).reshape(-1, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bcut", type=float, default=40.0)
    return parser.parse_args()


def summarize_split(run_dir: Path, native_root: Path, split: str, bcut: float, subset: set[str] | None = None) -> dict:
    """Micro-averaged metrics of one split; ``subset`` restricts the structure IDs."""
    manifest = native_root / "manifests" / f"{split}.txt"
    totals = init_metric_totals((1.0, 1.5, 2.0, 2.5, 3.0))
    missing = []
    for index, structure_id in enumerate(x.strip() for x in manifest.read_text().splitlines()):
        if not structure_id or (subset is not None and structure_id not in subset):
            continue
        prediction = run_dir / "evaluation" / split / "predictions" / f"{split}_{index:04d}" / "watgnn_pred.pdb"
        reference = native_root / split / structure_id / "watgnn.pdb"
        if not prediction.exists():
            missing.append(structure_id)
            continue
        metrics = gwcnn_compatible_metrics(
            coords_from_pdb(prediction),
            coords_from_pdb(reference, reference=True, bcut=bcut),
        )
        update_metric_totals(totals, metrics)
    result = finalize_metric_totals(totals)
    result["split"] = split
    result["expected_samples"] = sum(
        1 for line in manifest.read_text().splitlines()
        if line.strip() and (subset is None or line.strip() in subset))
    result["missing_predictions"] = missing
    return result


def main() -> int:
    args = parse_args()
    result = {
        "run_dir": str(args.run_dir),
        "native_root": str(args.native_root),
        "bcut": args.bcut,
        "validation": summarize_split(args.run_dir, args.native_root, "validation", args.bcut),
        "test": summarize_split(args.run_dir, args.native_root, "test", args.bcut),
    }
    # Structures with at least one reference water: the set shared with SuperWater and WaterFlow.
    for split in ("validation", "test"):
        with_water = args.native_root / "manifests" / f"{split}_with_water.txt"
        if with_water.is_file():
            ids = {line.strip() for line in with_water.read_text().splitlines() if line.strip()}
            result[f"{split}_with_water"] = summarize_split(args.run_dir, args.native_root, split, args.bcut, subset=ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
