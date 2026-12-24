from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import numpy as np

from .utils import pairwise_distances_np, unit_vector


def greedy_match(pred: np.ndarray, true: np.ndarray, cutoff: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy one-to-one nearest matching between predicted and true waters."""
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    if pred.shape[0] == 0 or true.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    d = pairwise_distances_np(pred, true)
    pairs = [(float(d[i, j]), i, j) for i in range(d.shape[0]) for j in range(d.shape[1]) if d[i, j] <= cutoff]
    pairs.sort(key=lambda x: x[0])
    used_p, used_t, out = set(), set(), []
    for dist, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        out.append((i, j, dist))
    if not out:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    return (
        np.asarray([x[0] for x in out], dtype=np.int64),
        np.asarray([x[1] for x in out], dtype=np.int64),
        np.asarray([x[2] for x in out], dtype=np.float32),
    )


def _cutoff_tag(cutoff: float) -> str:
    return f"{float(cutoff):.1f}".replace(".", "p")


def water_metrics(
    pred_coords: np.ndarray,
    true_coords: np.ndarray,
    pred_dipoles: np.ndarray | None = None,
    true_dipoles: np.ndarray | None = None,
    cutoff: float = 1.0,
) -> Dict[str, float]:
    pi, ti, dist = greedy_match(pred_coords, true_coords, cutoff=cutoff)
    n_pred = int(len(pred_coords))
    n_true = int(len(true_coords))
    n_match = int(len(dist))
    precision = n_match / max(n_pred, 1)
    coverage = n_match / max(n_true, 1)
    rmsd = float(np.sqrt(np.mean(dist ** 2))) if n_match else float("nan")
    out = {"precision": precision, "coverage": coverage, "rmsd": rmsd, "matches": float(n_match)}
    if pred_dipoles is not None and true_dipoles is not None and n_match:
        matched_true_dipoles = np.asarray(true_dipoles)[ti]
        valid_dipoles = np.linalg.norm(matched_true_dipoles, axis=-1) > 1e-6
        pd = unit_vector(np.asarray(pred_dipoles)[pi][valid_dipoles])
        td = unit_vector(matched_true_dipoles[valid_dipoles])
        if not len(td):
            return out
        cos = np.sum(pd * td, axis=-1).clip(-1.0, 1.0)
        out["dipole_cosine"] = float(np.mean(cos))
        out["dipole_angle_deg"] = float(np.degrees(np.arccos(np.mean(cos).clip(-1.0, 1.0))))
    return out


def gwcnn_compatible_metrics(
    pred_coords: np.ndarray,
    true_coords: np.ndarray,
    pred_dipoles: np.ndarray | None = None,
    true_dipoles: np.ndarray | None = None,
    cutoffs: Iterable[float] = (1.0, 1.5, 2.0, 2.5, 3.0),
) -> Dict[str, float]:
    """GalaxyWater-CNN-style greedy coordinate metrics for one sample.

    GalaxyWater-CNN reports precision/recall/F1, coordinate MAE, mean matched
    3D distance, and count MAE after one-to-one greedy matching at distance
    cutoffs.  This module also exposes Coverage as the same denominator as recall.
    """
    pred_coords = np.asarray(pred_coords, dtype=np.float32).reshape(-1, 3)
    true_coords = np.asarray(true_coords, dtype=np.float32).reshape(-1, 3)
    n_pred = int(len(pred_coords))
    n_true = int(len(true_coords))
    out: Dict[str, float] = {
        "pred_count": float(n_pred),
        "ref_count": float(n_true),
        "count_error": float(n_pred - n_true),
        "count_abs_error": float(abs(n_pred - n_true)),
    }

    has_dipoles = pred_dipoles is not None and true_dipoles is not None
    if has_dipoles:
        pred_dipoles = np.asarray(pred_dipoles, dtype=np.float32).reshape(-1, 3)
        true_dipoles = np.asarray(true_dipoles, dtype=np.float32).reshape(-1, 3)
        has_dipoles = (
            len(pred_dipoles) == n_pred
            and len(true_dipoles) == n_true
            and n_true > 0
            and bool(np.any(np.linalg.norm(true_dipoles, axis=-1) > 1e-6))
        )

    for cutoff in cutoffs:
        tag = _cutoff_tag(float(cutoff))
        pi, ti, dist = greedy_match(pred_coords, true_coords, cutoff=float(cutoff))
        n_match = int(len(dist))
        tp = n_match
        fp = n_pred - tp
        fn = n_true - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        if n_match:
            pred_m = pred_coords[pi]
            true_m = true_coords[ti]
            axis_mae = np.mean(np.abs(pred_m - true_m), axis=0)
            coord_mae = float(axis_mae.mean())
            mean_dist = float(np.mean(dist))
            rmsd = float(np.sqrt(np.mean(dist ** 2)))
        else:
            axis_mae = np.asarray([math.nan, math.nan, math.nan], dtype=np.float32)
            coord_mae = float("nan")
            mean_dist = float("nan")
            rmsd = float("nan")

        out.update(
            {
                f"tp_{tag}": float(tp),
                f"fp_{tag}": float(fp),
                f"fn_{tag}": float(fn),
                f"match_count_{tag}": float(n_match),
                f"precision_{tag}": float(precision),
                f"coverage_{tag}": float(recall),
                f"recall_{tag}": float(recall),
                f"f1_{tag}": float(f1),
                f"matched_rmsd_{tag}": rmsd,
                f"matched_mean_dist_{tag}": mean_dist,
                f"matched_coord_mae_{tag}": coord_mae,
                f"matched_coord_mae_x_{tag}": float(axis_mae[0]),
                f"matched_coord_mae_y_{tag}": float(axis_mae[1]),
                f"matched_coord_mae_z_{tag}": float(axis_mae[2]),
                f"precision@{float(cutoff):.1f}": float(precision),
                f"recall@{float(cutoff):.1f}": float(recall),
                f"f1@{float(cutoff):.1f}": float(f1),
                f"coord_mae@{float(cutoff):.1f}": coord_mae,
                f"mean_dist@{float(cutoff):.1f}": mean_dist,
                f"count_mae@{float(cutoff):.1f}": float(abs(n_pred - n_true)),
            }
        )
        if has_dipoles and n_match:
            matched_true_dipoles = true_dipoles[ti]
            valid_dipoles = np.linalg.norm(matched_true_dipoles, axis=-1) > 1e-6
            pd = unit_vector(pred_dipoles[pi][valid_dipoles])
            td = unit_vector(matched_true_dipoles[valid_dipoles])
            if not len(td):
                continue
            cos = np.sum(pd * td, axis=-1).clip(-1.0, 1.0)
            out[f"dipole_cosine_{tag}"] = float(np.mean(cos))
            out[f"dipole_angular_error_deg_{tag}"] = float(np.degrees(np.mean(np.arccos(cos))))
    return out


def init_metric_totals(cutoffs: Iterable[float] = (1.0, 1.5, 2.0, 2.5, 3.0)) -> Dict:
    cutoffs = [float(c) for c in cutoffs]
    return {
        "samples": 0,
        "pred_count": 0.0,
        "ref_count": 0.0,
        "count_abs": [],
        "count_error": [],
        "cutoffs": {
            _cutoff_tag(c): {
                "cutoff": c,
                "tp": 0.0,
                "fp": 0.0,
                "fn": 0.0,
                "matches": 0.0,
                "rmsd": [],
                "coord_mae": [],
                "mean_dist": [],
                "coord_mae_x": [],
                "coord_mae_y": [],
                "coord_mae_z": [],
                "dipole_cosine": [],
                "dipole_angle": [],
            }
            for c in cutoffs
        },
    }


def update_metric_totals(totals: Dict, metrics: Dict[str, float]) -> None:
    totals["samples"] += 1
    totals["pred_count"] += float(metrics.get("pred_count", 0.0))
    totals["ref_count"] += float(metrics.get("ref_count", 0.0))
    totals["count_abs"].append(float(metrics.get("count_abs_error", 0.0)))
    totals["count_error"].append(float(metrics.get("count_error", 0.0)))
    for tag, bucket in totals["cutoffs"].items():
        bucket["tp"] += float(metrics.get(f"tp_{tag}", 0.0))
        bucket["fp"] += float(metrics.get(f"fp_{tag}", 0.0))
        bucket["fn"] += float(metrics.get(f"fn_{tag}", 0.0))
        bucket["matches"] += float(metrics.get(f"match_count_{tag}", 0.0))
        for src, dst in (
            (f"matched_rmsd_{tag}", "rmsd"),
            (f"matched_coord_mae_{tag}", "coord_mae"),
            (f"matched_mean_dist_{tag}", "mean_dist"),
            (f"matched_coord_mae_x_{tag}", "coord_mae_x"),
            (f"matched_coord_mae_y_{tag}", "coord_mae_y"),
            (f"matched_coord_mae_z_{tag}", "coord_mae_z"),
            (f"dipole_cosine_{tag}", "dipole_cosine"),
            (f"dipole_angular_error_deg_{tag}", "dipole_angle"),
        ):
            val = metrics.get(src)
            if val is not None and np.isfinite(float(val)):
                bucket[dst].append(float(val))


def finalize_metric_totals(totals: Dict) -> Dict[str, float]:
    samples = max(int(totals.get("samples", 0)), 1)
    out: Dict[str, float] = {
        "samples": float(totals.get("samples", 0)),
        "pred_count_total": float(totals.get("pred_count", 0.0)),
        "ref_count_total": float(totals.get("ref_count", 0.0)),
        "pred_count_mean": float(totals.get("pred_count", 0.0) / samples),
        "ref_count_mean": float(totals.get("ref_count", 0.0) / samples),
        "count_mae": float(np.mean(totals["count_abs"])) if totals["count_abs"] else float("nan"),
        "count_error_mean": float(np.mean(totals["count_error"])) if totals["count_error"] else float("nan"),
    }
    for tag, bucket in totals["cutoffs"].items():
        tp, fp, fn = bucket["tp"], bucket["fp"], bucket["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        cutoff = float(bucket["cutoff"])
        out.update(
            {
                f"tp_{tag}": float(tp),
                f"fp_{tag}": float(fp),
                f"fn_{tag}": float(fn),
                f"match_count_{tag}": float(bucket["matches"]),
                f"precision_{tag}": float(precision),
                f"coverage_{tag}": float(recall),
                f"recall_{tag}": float(recall),
                f"f1_{tag}": float(f1),
                f"matched_rmsd_{tag}": float(np.mean(bucket["rmsd"])) if bucket["rmsd"] else float("nan"),
                f"matched_coord_mae_{tag}": float(np.mean(bucket["coord_mae"])) if bucket["coord_mae"] else float("nan"),
                f"matched_mean_dist_{tag}": float(np.mean(bucket["mean_dist"])) if bucket["mean_dist"] else float("nan"),
                f"matched_coord_mae_x_{tag}": float(np.mean(bucket["coord_mae_x"])) if bucket["coord_mae_x"] else float("nan"),
                f"matched_coord_mae_y_{tag}": float(np.mean(bucket["coord_mae_y"])) if bucket["coord_mae_y"] else float("nan"),
                f"matched_coord_mae_z_{tag}": float(np.mean(bucket["coord_mae_z"])) if bucket["coord_mae_z"] else float("nan"),
                f"precision@{cutoff:.1f}": float(precision),
                f"recall@{cutoff:.1f}": float(recall),
                f"f1@{cutoff:.1f}": float(f1),
                f"coord_mae@{cutoff:.1f}": float(np.mean(bucket["coord_mae"])) if bucket["coord_mae"] else float("nan"),
                f"mean_dist@{cutoff:.1f}": float(np.mean(bucket["mean_dist"])) if bucket["mean_dist"] else float("nan"),
                f"count_mae@{cutoff:.1f}": out["count_mae"],
            }
        )
        if bucket["dipole_cosine"]:
            out[f"dipole_cosine_{tag}"] = float(np.mean(bucket["dipole_cosine"]))
            out[f"dipole_angular_error_deg_{tag}"] = float(np.mean(bucket["dipole_angle"]))
    return out
