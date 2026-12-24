#!/usr/bin/env python3
"""Recompute the test-set summary of the paper from the per-protein table.

Reads results/per_protein_results.csv (one row per test protein and model) and
prints, for each model and pipeline (baseline or AminoPrior), the number of
predicted waters, TP / FP / FN and the micro-averaged precision / recall / F1
at 2.5 A. Counts are summed over all proteins before the ratios are taken.
Uses the Python standard library only.

    python3 scripts/summarize_results.py
    python3 scripts/summarize_results.py --out results/summary.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = (("superwater", "SuperWater"), ("watgnn", "WatGNN"), ("waterflow", "WaterFlow"))
PIPELINES = (("baseline", "baseline"), ("aminoprior", "AminoPrior"))
FIELDS = ("model", "pipeline", "proteins", "predicted", "tp", "fp", "fn",
          "precision", "recall", "f1")


def summarize(table: Path) -> list[dict]:
    with table.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for key, name in MODELS:
        selected = [row for row in rows if row["model"] == key]
        for prefix, label in PIPELINES:
            total = {c: sum(int(float(row[f"{prefix}_{c}"])) for row in selected)
                     for c in ("pred_count", "tp", "fp", "fn")}
            precision = total["tp"] / (total["tp"] + total["fp"])
            recall = total["tp"] / (total["tp"] + total["fn"])
            out.append({"model": name, "pipeline": label, "proteins": len(selected),
                        "predicted": total["pred_count"], "tp": total["tp"], "fp": total["fp"], "fn": total["fn"],
                        "precision": f"{precision:.3f}", "recall": f"{recall:.3f}",
                        "f1": f"{2 * precision * recall / (precision + recall):.3f}"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=REPO / "results" / "per_protein_results.csv")
    parser.add_argument("--out", type=Path, help="Also write the summary to this CSV file.")
    args = parser.parse_args()
    summary = summarize(args.table)
    print("| " + " | ".join(FIELDS) + " |")
    print("|" + "---|" * len(FIELDS))
    for row in summary:
        print("| " + " | ".join(str(row[field]) for field in FIELDS) + " |")
    if args.out:
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(summary)


if __name__ == "__main__":
    main()
