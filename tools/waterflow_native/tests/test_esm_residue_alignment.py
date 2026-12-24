from types import SimpleNamespace

import numpy as np
import pytest
import torch

from waterflow_native.common import upstream_path


class EmbeddingFixture:
    """Row-labelled test features, never used as production ESM3 embeddings."""
    def encode(self, protein):
        self.protein = protein
        return protein

    def logits(self, protein, config):
        rows = torch.arange(len(protein.sequence) + 2, dtype=torch.float32)
        return SimpleNamespace(embeddings=rows[None, :, None].expand(1, -1, 1536))


@pytest.mark.parametrize("residues,expected", [
    ([("CSD", 1, "", "A"), ("CYS", 1, "", "A")], "XC"),
    ([("MSE", 1, "", "A"), ("MET", 1, "", "A")], "M"),
    ([("CYS", 1, "A", "A"), ("CYS", 1, "B", "A")], "CC"),
    ([("ALA", 1, "", "A"), ("ALA", 1, "", "B")], "AA"),
    ([("ALA", 1, "", "A"), ("ALA", 3, "", "A")], "AA"),
    ([("ALA", 1, "", "A"), ("CYS", 2, "", "A"), ("ALA", 1, "", "A")], "ACA"),
])
def test_embeddings_follow_graph_residue_segmentation(tmp_path, residues, expected):
    upstream_path()
    import biotite.structure as bts
    from biotite.structure.io.pdb import PDBFile
    from scripts.generate_esm_embeddings import compute_esm_embeddings
    from src.dataset import parse_asu_with_biotite
    from src.inference_graph import _residue_indexing

    atoms = bts.AtomArray(4 * len(residues))
    for index, (name, number, insertion, chain) in enumerate(residues):
        selection = slice(4 * index, 4 * index + 4)
        atoms.res_name[selection] = name
        atoms.res_id[selection] = number
        atoms.ins_code[selection] = insertion
        atoms.chain_id[selection] = chain
        atoms.atom_name[selection] = ["N", "CA", "C", "O"]
        atoms.element[selection] = ["N", "C", "C", "O"]
        atoms.hetero[selection] = name in {"CSD", "MSE"}
        atoms.coord[selection] = np.array([[0, 0, 0], [1.4, 0, 0], [2.4, 1, 0], [2.5, 2.2, 0]]) + 4 * index
    path = tmp_path / "structure.pdb"
    pdb = PDBFile()
    pdb.set_structure(atoms)
    pdb.write(path)

    model = EmbeddingFixture()
    result = compute_esm_embeddings(path, model)
    assert result is not None
    protein_atoms, _, _ = parse_asu_with_biotite(path)
    atom_rows, graph_residues, _ = _residue_indexing(protein_atoms)
    assert result["sequence"] == model.protein.sequence.replace("|", "") == expected
    assert result["num_residues"] == graph_residues == len(expected)
    assert result["residue_embeddings"].shape == (graph_residues, 1536)
    kept_rows = torch.tensor([i + 1 for i, aa in enumerate(model.protein.sequence) if aa != "|"], dtype=torch.float32)
    torch.testing.assert_close(result["residue_embeddings"][:, 0], kept_rows)
    assert atom_rows.shape[0] == len(protein_atoms)
    assert atom_rows.min() == 0 and atom_rows.max() == graph_residues - 1
