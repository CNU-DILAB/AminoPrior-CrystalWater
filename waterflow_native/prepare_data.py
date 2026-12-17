"""Convert existing RED30 inputs to WaterFlow's <ID>/<ID>_final.pdb layout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .common import (
    DEFAULT_DATA, DEFAULT_PREPARED, WATER_NAMES, read_ids, sha256,
    water_pdb, water_records, write_json, xyz_records,
)


def prepare(data_root: Path, split_dir: Path, out: Path, bcut: float = 40.0,
            shared_dir: Path | None = None) -> dict:
    if not 0 < bcut < float("inf"):
        raise ValueError("bcut must be finite and positive")
    split_ids = {s: read_ids(split_dir / f"{s}.txt") for s in ("train", "validation", "test")}
    seen = set()
    for split, ids in split_ids.items():
        if seen.intersection(ids):
            raise ValueError(f"Sample overlap between RED30 splits: {split}")
        seen.update(ids)
    specification = {
        "format_version": 1, "data_root": str(data_root.resolve()),
        "split_dir": str(split_dir.resolve()), "bcut": bcut,
        "shared_dir": str((shared_dir or data_root / "superwater_shared").resolve()),
        "manifest_sha256": {s: sha256(split_dir / f"{s}.txt") for s in split_ids},
    }
    protocol_file = out / "protocol.json"
    if protocol_file.exists():
        old = json.loads(protocol_file.read_text())
        if old["specification"] != specification:
            raise ValueError(f"Prepared dataset settings changed. Choose another PREPARED_DIR: {out}")

    rows, splits, signatures = [], {}, []
    shared = shared_dir or data_root / "superwater_shared"
    for split, ids in split_ids.items():
        positive = []
        for sid in ids:
            protein = shared / sid / f"{sid}_protein_processed.pdb"
            truth = shared / sid / f"{sid}_water.pdb"
            if not (protein.is_file() and truth.is_file()):
                protein = truth = data_root / split / sid / "watgnn.pdb"
            if not protein.is_file() or not truth.is_file():
                raise FileNotFoundError(f"Missing RED30 structure/water for {split}/{sid}")
            water_lines = water_records(truth, bcut)
            protein_lines = []
            for line in protein.read_text().splitlines():
                if line.startswith("ENDMDL"):
                    break
                if not line.startswith(("ATOM  ", "HETATM")):
                    continue
                if line[17:20].strip().upper() in WATER_NAMES:
                    continue
                element = line[76:78].strip().upper()
                if element in {"H", "D"} or (not element and line[12:16].strip().startswith("H")):
                    continue
                protein_lines.append(line)
            if not protein_lines:
                raise ValueError(f"Empty protein: {sid}")
            # Biotite sees only the requested chain/context and the existing RED30
            # reference oxygens. No crystal cell is invented for these chain crops.
            water_text = water_pdb(xyz_records(water_lines))
            combined = []
            for serial, line in enumerate(protein_lines, 1):
                if serial >= 90000:
                    raise ValueError(f"Too many protein atoms for PDB format: {sid}")
                combined.append(line[:6] + f"{serial:5d}" + line[11:] + "\n")
            for serial, line in enumerate(water_text.splitlines(), len(protein_lines) + 1):
                if line.startswith("HETATM"):
                    combined.append(line[:6] + f"{serial:5d}" + line[11:] + "\n")
            combined.append("END\n")
            structure = out / "structures" / sid / f"{sid}_final.pdb"
            reference = out / "references" / f"{sid}_water.pdb"
            content = "".join(combined)
            signature = hashlib.sha256(content.encode()).hexdigest()
            signatures.append((sid, signature))
            if structure.exists() and structure.read_text() != content:
                raise ValueError(f"Source changed for prepared structure {sid}; choose a new PREPARED_DIR")
            structure.parent.mkdir(parents=True, exist_ok=True)
            reference.parent.mkdir(parents=True, exist_ok=True)
            structure.write_text(content)
            reference.write_text(water_text)
            if water_lines:
                positive.append(sid)
            rows.append({"sample_id": sid, "split": split, "reference_waters": len(water_lines),
                         "source_protein": str(protein.resolve()), "source_water": str(truth.resolve()),
                         "prepared_structure": str(structure.resolve()), "structure_sha256": signature})
        splits[split] = {"all": len(ids), "with_water": len(positive),
                         "empty_reference_ids": [sid for sid in ids if sid not in set(positive)]}
        manifest = out / "manifests"
        manifest.mkdir(parents=True, exist_ok=True)
        for name, values in ((f"{split}_all_ids.txt", ids), (f"{split}_with_water_ids.txt", positive)):
            (manifest / name).write_text("".join(f"{sid}\n" for sid in values))
        # Official trainers require nonempty targets. Inference uses all_ids.
        (manifest / f"{split}.txt").write_text("".join(f"{sid}_final\n" for sid in positive))
        original_positive = split_dir / f"{split}_with_water.txt"
        if original_positive.exists() and set(read_ids(original_positive)) != set(positive):
            raise ValueError(f"Reference selection differs from {original_positive}; check DATA_ROOT and BCUT")
    (out / "manifests" / "all.txt").write_text("".join(f"{sid}_final\n" for sid, _ in signatures))
    (out / "manifests" / "confidence.txt").write_text(
        (out / "manifests" / "train.txt").read_text() + (out / "manifests" / "validation.txt").read_text())
    with (out / "samples.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    fingerprint = hashlib.sha256(json.dumps(signatures).encode()).hexdigest()
    result = {"specification": specification, "splits": splits, "dataset_sha256": fingerprint,
              "targets": "RED30 water oxygen coordinates with B < bcut; no additional WaterFlow target filters",
              "context": "existing chain-level protein; no symmetry mates"}
    write_json(protocol_file, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--shared-dir", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--bcut", type=float, default=40.0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_root, args.split_dir or args.data_root / "manifests",
                             args.out, args.bcut, args.shared_dir), indent=2))


if __name__ == "__main__":
    main()
