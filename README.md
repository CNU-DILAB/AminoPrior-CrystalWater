# 💧 Amino-Prior Candidate Generation for Crystal Water Prediction

Code for the paper *"Molecular Dynamics–Derived Amino Acid Hydration Priors for Candidate
Generation in Protein Crystal Water Prediction"*.

This repository trains and evaluates three hydration-water predictors (**SuperWater**, **WatGNN**
and **WaterFlow**), each in two modes:

| Mode | Where the initial candidate positions come from |
|---|---|
| `original` | each model's own scheme (Gaussian noise, atom grid, or `uniform_ball`) |
| `amino_prior` | a frozen, pretrained network (the **amino prior**) that proposes likely water positions around each residue |

Everything else is the same in both modes. Each model is trained from scratch; the amino prior is
never updated.

> 📦 **Included:** code of the three models, the amino-prior network with two pretrained
> checkpoints, shared evaluation code, and one script per step.
> 🚫 **Not included:** the dataset and any trained model, prediction or result file.

## ⚙️ Requirements

- Linux x86-64 with an NVIDIA GPU (SuperWater training needs a GPU)
- `git` and the Python version of the model you want to run
- Protein structures with crystallographic waters as PDB files, already split into
  training, validation and test sets

## 🚀 Quick start

The commands use SuperWater as the example. Run them in the repository folder.

### 1️⃣ Get the code

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2️⃣ Install one environment

Each model has its own environment. You only need the one you run.

| Model | Python | Requirements file | Environment folder |
|---|---|---|---|
| SuperWater | 3.11 | `requirements-superwater.txt` | `.venv-superwater` |
| WatGNN | 3.10 | `requirements-watgnn.txt` | `.venv-watgnn` |
| WaterFlow | 3.12 | `requirements-waterflow.txt` | `.venv-waterflow` |

```bash
python3.11 -m venv .venv-superwater
.venv-superwater/bin/pip install -r requirements-superwater.txt
```

The scripts find `.venv-<model>` by themselves; nothing has to be activated.
Before installing WatGNN or WaterFlow, see the
[installation notes](docs/DETAILS.md#installation-notes).

### 3️⃣ Prepare the data

Put one PDB file per protein chain (protein atoms and `HOH` waters, original B-factors) in three
folders, then convert them once:

```text
split_pdbs/
  train/1ABC_A.pdb  ...
  validation/3DEF_A.pdb  ...
  test/4GHI_A.pdb  ...
```

```bash
python3 scripts/prepare_dataset.py --source-root split_pdbs --output-root data
```

Only water oxygens with a B-factor below 40 are kept as reference waters.

### 4️⃣ Train

```bash
MODE=original    scripts/train_superwater.sh
MODE=amino_prior scripts/train_superwater.sh
```

### 5️⃣ Evaluate

```bash
MODE=original    scripts/evaluate_superwater.sh
MODE=amino_prior scripts/evaluate_superwater.sh
```

💡 A full training takes a long time. Try a
[short trial run](docs/DETAILS.md#short-trial-run) first.

## 🧪 Other models

```bash
# WatGNN
MODE=amino_prior scripts/train_watgnn.sh
MODE=amino_prior scripts/evaluate_watgnn.sh

# WaterFlow (one command runs training and evaluation)
MODE=amino_prior scripts/train_waterflow.sh --stage all
```

Replace `amino_prior` with `original` for the baseline runs.

## 📊 Results

Each model writes a JSON file under `outputs/`. A predicted water counts as correct when it is
matched, one to one, to a reference water within the cutoff distance (`2p5` = 2.5 Å).

| Model | Metrics file | Test-set numbers |
|---|---|---|
| SuperWater | `superwater_<run>/metrics_test_cap0p05.json` | `summary` → `precision@2.5`, `recall@2.5`, `f1@2.5` |
| WatGNN | `watgnn_<run>_per_residue/eval_best/metrics_summary.json` | `test_with_water` → `precision_2p5`, `recall_2p5`, `f1_2p5` |
| WaterFlow | `waterflow_<run>/evaluation/metrics_summary.json` | `thresholds` → `0.5` → `test` → `common_with_water` → `precision_2p5`, `recall_2p5`, `f1_2p5` |

`<run>` is `original`, `amino_prior_pdb` or `amino_prior_md`.

## 🎛️ Settings

Settings are environment variables written in front of a script.

| Variable | Values | Default |
|---|---|---|
| `MODE` | `original`, `amino_prior` | `original` |
| `AMINO_MODEL` | `pdb` (trained on crystallographic waters), `md` (trained on MD hydration data) | `pdb` |
| `DATA_ROOT` | prepared dataset | `data/` |
| `OUT_ROOT` | checkpoints, predictions, metrics | `outputs/` |
| `DEVICE` | `cuda`, `cpu` | `cuda` |

Use the same values for training and for evaluation, for example:

```bash
MODE=amino_prior AMINO_MODEL=md scripts/train_watgnn.sh
MODE=amino_prior AMINO_MODEL=md scripts/evaluate_watgnn.sh
```

## 📝 Good to know

- **MD-derived prior.** The prior trained on MD hydration data is selected with `AMINO_MODEL=md`.
- **WatGNN labels.** Grid probes keep the upstream WatGNN labels. Prior probes are labelled by
  distance: a probe is positive if its nearest reference water is within 2.5 Å.
- **WaterFlow confidence target.** The pipeline trains the confidence model with the official
  0.5–1.5 Å target. `scripts/retrain_waterflow_confidence.sh` retrains it with a 2.5 Å binary
  target ([details](docs/DETAILS.md#waterflow)).

## 📚 More

- 📖 [Detailed guide](docs/DETAILS.md): installation check, trial run, model options,
  installation notes, troubleshooting, repository layout
- ⚖️ [Third-party code and licences](THIRD_PARTY_NOTICES.md)
