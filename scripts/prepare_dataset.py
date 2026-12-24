#!/usr/bin/env python3
"""Convert split PDB files into the input layout shared by the three models.

Input:  <source-root>/{train,validation,test}/<ID>.pdb
        Each file holds one protein chain together with its crystallographic
        waters; the B-factor column must be preserved.

Output: <output-root>/
          manifests/<split>.txt              all structure IDs
          manifests/<split>_with_water.txt   IDs with at least one retained water
          <split>/<ID>/watgnn.pdb            unmodified copy (WatGNN applies the same
                                             B-factor cutoff when it reads the file)
          superwater_shared/<ID>/<ID>_protein_processed.pdb   protein atoms
          superwater_shared/<ID>/<ID>_water.pdb    water oxygens with B < bcut
          superwater_shared/<ID>/<ID>_water.mol2   the same waters in MOL2 format

Only water oxygens with a B-factor below ``--bcut`` (default 40) are kept as
reference waters. Uses the Python standard library only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SPLITS = ("train", "validation", "test")
WATER_RESNAMES = {"HOH", "WAT", "H2O", "DOD"}
WATER_ATOM_NAMES = {"O", "OW", "OH2", "OD"}


def atom_records(text: str) -> list[str]:
    return [line for line in text.splitlines(keepends=True) if line.startswith(("ATOM", "HETATM"))]


def normalize_element(line: str) -> str:
    """Fill the right-aligned PDB element column when it is empty."""
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if not element:
        atom_name = line[12:16].strip()
        element = "".join(ch for ch in atom_name if ch.isalpha())[:1].upper()
    return line[:76] + f"{element:>2}" + line[78:]


def is_water(line: str) -> bool:
    return line[17:20].strip().upper() in WATER_RESNAMES


def is_water_oxygen(line: str) -> bool:
    return is_water(line) and line[12:16].strip().upper() in WATER_ATOM_NAMES


def b_factor(line: str) -> float:
    try:
        return float(line[60:66])
    except (ValueError, IndexError):
        return 0.0


def write_mol2(path: Path, structure_id: str, water_lines: list[str]) -> None:
    rows = [(i, float(l[30:38]), float(l[38:46]), float(l[46:54])) for i, l in enumerate(water_lines, start=1)]
    output = [
        "@<TRIPOS>MOLECULE\n",
        f"{structure_id}_water\n",
        f"{len(rows)} 0 0 0 0\n",
        "SMALL\n",
        "NO_CHARGES\n",
        "\n",
        "@<TRIPOS>ATOM\n",
    ]
    output.extend(
        f"{idx:>7} O{idx:<5} {x:>10.4f} {y:>10.4f} {z:>10.4f} O.3       1 WAT      0.0000\n"
        for idx, x, y, z in rows
    )
    path.write_text("".join(output))


def prepare_one(source: Path, split_dir: Path, shared_root: Path, bcut: float) -> dict:
    structure_id = source.stem
    text = source.read_text(errors="replace")
    records = atom_records(text)
    waters = [normalize_element(l) for l in records if is_water_oxygen(l) and b_factor(l) < bcut]
    protein = [normalize_element(l) for l in records if not is_water(l)]

    native = split_dir / structure_id
    native.mkdir(parents=True, exist_ok=True)
    (native / "watgnn.pdb").write_text(text)

    shared = shared_root / structure_id
    shared.mkdir(parents=True, exist_ok=True)
    (shared / f"{structure_id}_protein_processed.pdb").write_text("".join(protein) + "END\n")
    (shared / f"{structure_id}_water.pdb").write_text("".join(waters) + "END\n")
    write_mol2(shared / f"{structure_id}_water.mol2", structure_id, waters)
    return {"id": structure_id, "protein_records": len(protein), "water_oxygen_records_below_bcut": len(waters)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "prepared")
    parser.add_argument("--bcut", type=float, default=40.0, help="Keep water oxygens with B-factor below this value.")
    args = parser.parse_args()

    seen: dict[str, str] = {}
    summary = {"bcut": args.bcut, "counts": {}, "water_counts": {}}
    manifests = args.output_root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        sources = sorted((args.source_root / split).glob("*.pdb"))
        if not sources:
            raise FileNotFoundError(f"No PDB files in {args.source_root / split}")
        rows = []
        for source in sources:
            if source.stem in seen:
                raise ValueError(f"{source.stem} appears in both {seen[source.stem]} and {split}")
            seen[source.stem] = split
            rows.append(prepare_one(source, args.output_root / split, args.output_root / "superwater_shared", args.bcut))
        (manifests / f"{split}.txt").write_text("".join(f"{r['id']}\n" for r in rows))
        (manifests / f"{split}_with_water.txt").write_text(
            "".join(f"{r['id']}\n" for r in rows if r["water_oxygen_records_below_bcut"] > 0))
        summary["counts"][split] = len(rows)
        summary["water_counts"][split] = {
            "total": sum(r["water_oxygen_records_below_bcut"] for r in rows),
            "zero_structures": sum(r["water_oxygen_records_below_bcut"] == 0 for r in rows),
        }
    (args.output_root / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
