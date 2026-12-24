# 🗃️ Datasets

The paper uses two datasets.

| Folder | Dataset | In this repository |
|---|---|---|
| `crystal_water/` | protein crystal structures with crystallographic waters, used to train and test the three benchmark models | ID list of the test set |
| `amino_acid_md/` | hydration data from MD simulations of capped amino acids, used to pretrain AminoPrior | description only |

Not yet included: the ID lists of the training and validation sets, and the MD hydration records.

## Crystal water dataset

Structures were taken from the RCSB Protein Data Bank (search of August 21, 2026) with these
criteria:

1. X-ray crystal structure, resolution 2.0 Å or better, at least 10 crystallographic waters
2. apo structure (no bound ligand), organized by chain
3. one representative per UniProt accession (5,627 representatives)
4. clustering with MMseqs2 at 30% sequence identity (3,857 clusters)
5. split by cluster into 3,087 training, 386 validation and 384 test entries

An entry is named `<PDB ID>_<chain>`, for example `1AMX_A`.
[`crystal_water/test_ids.txt`](crystal_water/test_ids.txt) lists the 384 test entries.

The structure files themselves are not redistributed here. To use them:

1. Download the entries from https://www.rcsb.org and write one PDB file per chain, keeping the
   `HOH` records and the B-factors unchanged.
2. Sort the files into `split_pdbs/train/`, `split_pdbs/validation/` and `split_pdbs/test/`.
3. Convert them:

   ```bash
   python3 scripts/prepare_dataset.py --source-root split_pdbs --output-root data/prepared
   ```

The converted dataset is written to `data/prepared/`, which Git ignores. Water oxygens with a
B-factor below 40 Å² are kept as reference waters.

## Amino acid MD dataset

See [`amino_acid_md/README.md`](amino_acid_md/README.md).
