#!/usr/bin/env python3
"""Evaluate upstream SuperWater centroid outputs with the shared water metrics."""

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

from water_metrics.metrics import (  # noqa: E402
    finalize_metric_totals,
    gwcnn_compatible_metrics,
    init_metric_totals,
    update_metric_totals,
)


def read_xyz_txt(path: Path) -> np.ndarray:
    if not path.exists() or not path.read_text().strip():
        return np.empty((0, 3), dtype=np.float32)
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 3:
            rows.append([float(fields[0]), float(fields[1]), float(fields[2])])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 3)


def read_water_pdb(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            rows.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--prediction-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cutoffs", default="1.0,1.5,2.0,2.5,3.0")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    prediction_root = Path(args.prediction_root)
    ids = [x.strip() for x in Path(args.split_manifest).read_text().splitlines() if x.strip()]
    cutoffs = [float(x) for x in args.cutoffs.split(",") if x.strip()]
    totals = init_metric_totals(cutoffs)
    per_file = []

    for pid in ids:
        truth_path = data_root / pid / f"{pid}_water.pdb"
        pred_path = prediction_root / pid / f"{pid}_centroid.txt"
        truth = read_water_pdb(truth_path)
        pred = read_xyz_txt(pred_path)
        metrics = gwcnn_compatible_metrics(pred, truth, cutoffs=cutoffs)
        metrics["id"] = pid
        metrics["prediction_path"] = str(pred_path)
        metrics["truth_path"] = str(truth_path)
        metrics["prediction_exists"] = pred_path.exists()
        update_metric_totals(totals, metrics)
        per_file.append(metrics)

    summary = finalize_metric_totals(totals)
    payload = {
        "summary": summary,
        "per_file": per_file,
        "split_manifest": str(Path(args.split_manifest).resolve()),
        "prediction_root": str(prediction_root.resolve()),
        "cutoffs": cutoffs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
