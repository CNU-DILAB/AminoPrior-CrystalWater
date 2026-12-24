# 💧 AminoPrior: Candidate Generation for Crystal Water Prediction

Code, data lists and results for the paper *"Molecular Dynamics–Derived Amino Acid Hydration
Priors for Candidate Generation in Protein Crystal Water Prediction"*.

**AminoPrior** is a pretrained network that proposes likely water positions around each residue.
This repository trains and evaluates three benchmark models (**SuperWater**, **WatGNN** and
**WaterFlow**), each as two pipelines:

| Pipeline | `MODE` | Where the initial candidate positions come from |
|---|---|---|
| baseline | `baseline` | each model's own scheme (Gaussian noise, atom grid, or `uniform_ball`) |
| AminoPrior | `aminoprior` | the frozen, pretrained AminoPrior |

Everything else is the same in both pipelines. Each model is trained from scratch; AminoPrior is
never updated.

## 🗂️ Repository layout

```text
data/      dataset description and structure ID lists
scripts/   one script per step: prepare data, train, evaluate, summarize results
tools/     model code: AminoPrior, the three benchmark models, shared evaluation metrics
results/   per-protein results of the paper and their summary
docs/      detailed guide
```

> 📦 **Included:** the AminoPrior network with its pretrained weights, code of the three models,
> shared evaluation code, the test-set ID list and the per-protein results of the paper.
> 🚫 **Not included:** structure files and trained SuperWater / WatGNN / WaterFlow models.
> See [data/README.md](data/README.md) for how to obtain the structures.

## ⚙️ Requirements

- Linux x86-64 with an NVIDIA GPU (SuperWater training needs a GPU)
- `git` and the Python version of the model you want to run
- Protein structures with crystallographic waters as PDB files, already split into
  training, validation and test sets

## 🚀 Quick start

The commands use SuperWater as the example. Run them in the repository folder.

### 1️⃣ Get the code

```bash
git clone https://github.com/CNU-DILAB/AminoPrior-CrystalWater.git
cd AminoPrior-CrystalWater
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

Put one PDB file per protein chain (protein atoms and `HOH` waters, B-factors unchanged) in three
folders, then convert them once:

```text
split_pdbs/
  train/1ABC_A.pdb  ...
  validation/3DEF_A.pdb  ...
  test/4GHI_A.pdb  ...
```

```bash
python3 scripts/prepare_dataset.py --source-root split_pdbs --output-root data/prepared
```

Only water oxygens with a B-factor below 40 are kept as reference waters.

### 4️⃣ Train

```bash
MODE=baseline   scripts/train_superwater.sh
MODE=aminoprior scripts/train_superwater.sh
```

### 5️⃣ Evaluate

```bash
MODE=baseline   scripts/evaluate_superwater.sh
MODE=aminoprior scripts/evaluate_superwater.sh
```

💡 A full training takes a long time. Try a
[short trial run](docs/DETAILS.md#short-trial-run) first.
If a script stops with `Permission denied`, start it with `bash`, for example
`MODE=baseline bash scripts/train_superwater.sh`.

## 🧪 Other models

```bash
# WatGNN
MODE=aminoprior scripts/train_watgnn.sh
MODE=aminoprior scripts/evaluate_watgnn.sh

# WaterFlow (one command runs training and evaluation)
MODE=aminoprior scripts/train_waterflow.sh --stage all
```

Replace `aminoprior` with `baseline` for the baseline pipeline.

## 📊 Results

### Results of the paper

[results/per_protein_results.csv](results/per_protein_results.csv) holds the results of every
test protein for the three models, for the baseline and the AminoPrior-based pipeline. The summary below is computed
from that table (384 test proteins, 45,435 reference waters, one-to-one matching within 2.5 Å,
counts summed over proteins):

| Model | Pipeline | Predicted | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| SuperWater | baseline | 19,731 | 11,674 | 8,057 | 33,761 | 0.592 | 0.257 | 0.358 |
| SuperWater | AminoPrior | 34,467 | 18,227 | 16,240 | 27,208 | 0.529 | 0.401 | 0.456 |
| WatGNN | baseline | 125,142 | 31,897 | 93,245 | 13,538 | 0.255 | 0.702 | 0.374 |
| WatGNN | AminoPrior | 87,462 | 27,410 | 60,052 | 18,025 | 0.313 | 0.603 | 0.412 |
| WaterFlow | baseline | 77,868 | 24,428 | 53,440 | 21,007 | 0.314 | 0.538 | 0.396 |
| WaterFlow | AminoPrior | 75,256 | 24,889 | 50,367 | 20,546 | 0.331 | 0.548 | 0.412 |

Recompute it with:

```bash
python3 scripts/summarize_results.py
```

### Results of your own runs

Each model writes a JSON file under `outputs/`. A predicted water counts as correct when it is
matched, one to one, to a reference water within the cutoff distance (`2p5` = 2.5 Å).

| Model | Metrics file | Test-set numbers |
|---|---|---|
| SuperWater | `superwater_<run>/metrics_test_cap0p05.json` | `summary` → `precision@2.5`, `recall@2.5`, `f1@2.5` |
| WatGNN | `watgnn_<run>_per_residue/eval_best/metrics_summary.json` | `test_with_water` → `precision_2p5`, `recall_2p5`, `f1_2p5` |
| WaterFlow | `waterflow_<run>/evaluation/metrics_summary.json` | `thresholds` → `0.5` → `test` → `common_with_water` → `precision_2p5`, `recall_2p5`, `f1_2p5` |

`<run>` is `baseline` or `aminoprior`.

## 🎛️ Settings

Settings are environment variables written in front of a script.

| Variable | Values | Default |
|---|---|---|
| `MODE` | `baseline`, `aminoprior` | `baseline` |
| `DATA_ROOT` | prepared dataset | `data/prepared/` |
| `OUT_ROOT` | checkpoints, predictions, metrics | `outputs/` |
| `DEVICE` | `cuda`, `cpu` | `cuda` |

Use the same values for training and for evaluation, for example:

```bash
MODE=aminoprior OUT_ROOT=outputs_run2 scripts/train_watgnn.sh
MODE=aminoprior OUT_ROOT=outputs_run2 scripts/evaluate_watgnn.sh
```

## 📝 Good to know

- **AminoPrior weights.** `tools/AminoPrior/amino_model_md.pt` was trained on MD hydration data
  of capped amino acids and is used as it is. `AMINO_MODEL_PATH` selects another checkpoint of the
  same network.
- **WatGNN labels.** Grid probes keep the upstream WatGNN labels. AminoPrior probes are labelled by
  distance: a probe is positive if its nearest reference water is within 2.5 Å.
- **WaterFlow confidence target.** The pipeline trains the confidence model with the official
  0.5–1.5 Å target. `scripts/retrain_waterflow_confidence.sh` retrains it with a 2.5 Å binary
  target ([details](docs/DETAILS.md#waterflow)). The results of the paper use the 2.5 Å binary
  target in both pipelines.

## 📚 More

- 📖 [Detailed guide](docs/DETAILS.md): installation check, trial run, model options,
  installation notes, troubleshooting, repository layout
- 🗃️ [Datasets](data/README.md) and [results](results/README.md)
- ⚖️ [Third-party code and licences](THIRD_PARTY_NOTICES.md)
