# 📊 Results of the paper

| File | Content |
|---|---|
| `per_protein_results.csv` | one row per test protein and model (384 proteins × 3 models) |
| `summary.csv` | totals and micro-averaged metrics per model, computed from the table above |

Recompute the summary with:

```bash
python3 scripts/summarize_results.py --out results/summary.csv
```

## Columns of `per_protein_results.csv`

`sample_id` is the entry (`<PDB ID>_<chain>`), `model` is `superwater`, `watgnn` or `waterflow`,
and `residue_count` is the number of residues. Most other columns come in three groups with the
same names:

| Prefix | Meaning |
|---|---|
| `original_` | the model with its own candidate generation |
| `amino_prior_` | the model with AminoPrior candidates |
| `delta_` | `amino_prior_` minus `original_` |

| Column | Meaning |
|---|---|
| `pred_count` | number of predicted waters |
| `native_count` | number of reference waters (crystallographic water oxygens with B-factor < 40 Å²) |
| `tp`, `fp`, `fn` | true positives, false positives and false negatives after one-to-one matching within 2.5 Å |
| `precision`, `recall`, `f1` | metrics of this protein |

The remaining columns (`protein_clash_count`, the `water_water` and `nearest_water` columns and
the distance columns) describe the geometry of the predicted waters.
