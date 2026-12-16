# Hydration-water predictors with an amino-prior candidate stage

Hydration-water predictors take a protein structure and predict where ordered water molecules
sit on its surface. This repository trains and evaluates three such predictors (SuperWater,
WatGNN and WaterFlow), each in two modes:

| Mode | Where the model's initial candidate positions come from |
|---|---|
| `original` | each model's own scheme (SuperWater: Gaussian noise; WatGNN: atom grid; WaterFlow: `uniform_ball`) |
| `amino_prior` | a frozen, pretrained network (the "amino prior") that proposes likely water positions around each residue |

Everything else (architecture, loss, optimizer, data, post-processing, evaluation) is the same in
both modes, with one exception for WatGNN described in [Label rule](#label-rule).
Each model is trained from scratch in both modes; the amino prior is never updated.

**Included:** the code of the three models, the amino-prior network with two pretrained
checkpoints, the shared evaluation code, and one script per step.
**Not included:** the dataset, and any trained model, prediction or result file. You train the
models yourself on data you provide (see [step 4](#4-prepare-the-data)).

Contents of this page:
[What you need](#what-you-need) ·
[First run, step by step](#first-run-step-by-step) ·
[Settings](#settings) ·
[Model details](#model-details) ·
[Installation notes](#installation-notes) ·
[Troubleshooting](#troubleshooting) ·
[Background](#background)

## What you need

- A Linux x86-64 machine with an NVIDIA GPU and its driver. WatGNN and WaterFlow can also run on
  CPU (`DEVICE=cpu`), which is only practical for small trials; SuperWater training needs a GPU.
- `git`, and Python in the version of the model you want to run (table in step 2).
  You only need the environment of the model you run.
- Several GB of disk per environment (6-7 GB each for SuperWater and WaterFlow).
- Protein structures with their crystallographic waters, as PDB files, already divided into
  training, validation and test sets.

## First run, step by step

The commands use SuperWater as the example. For another model, swap the names as shown in the
table of step 2. All commands are typed in the repository folder.

### 1. Get the code

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Install the environment of one model

The three models need different PyTorch builds, so each has its own environment.

| Model | Python | Requirements file | Environment folder |
|---|---|---|---|
| SuperWater | 3.11 | `requirements-superwater.txt` | `.venv-superwater` |
| WatGNN | 3.10 | `requirements-watgnn.txt` | `.venv-watgnn` |
| WaterFlow | 3.12 | `requirements-waterflow.txt` | `.venv-waterflow` |

```bash
python3.11 -m venv .venv-superwater
.venv-superwater/bin/pip install -r requirements-superwater.txt
```

The scripts find `.venv-<model>` in the repository folder by themselves; you do not have to
activate anything.

If `python3.11` is not installed, conda can provide it. Then the scripts use the active
environment:

```bash
conda create -n superwater python=3.11 -y
conda activate superwater
pip install -r requirements-superwater.txt
```

Before installing WatGNN or WaterFlow, read [Installation notes](#installation-notes): each has
one step that can fail on some systems.

### 3. Check the installation

Run the line of the model you installed. It should print `... environment OK` and
`GPU available: True`.

```bash
# SuperWater
.venv-superwater/bin/python -c "import torch, torch_geometric, torch_cluster, torch_scatter, e3nn, esm, rdkit, Bio; from openbabel import openbabel; print('SuperWater environment OK | torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"

# WatGNN
.venv-watgnn/bin/python -c "import torch, dgl, e3nn, scipy, se3_transformer; print('WatGNN environment OK | torch', torch.__version__, '| dgl', dgl.__version__, '| GPU available:', torch.cuda.is_available())"

# WaterFlow
.venv-waterflow/bin/python -c "import torch, torch_geometric, torch_scatter, torch_cluster, biotite, pymol2, esm; print('WaterFlow environment OK | torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
```

With a conda environment, replace `.venv-<model>/bin/python` by `python`.
An error here is explained in [Troubleshooting](#troubleshooting).

### 4. Prepare the data

Put your PDB files in three folders, one file per protein chain. The file name is used as the
structure ID. Each file holds the protein atoms and its water molecules (residue name `HOH`),
with the original B-factors.

```text
split_pdbs/
  train/1ABC_A.pdb  train/2XYZ_B.pdb  ...
  validation/3DEF_A.pdb  ...
  test/4GHI_A.pdb  ...
```

Convert them once into the layout that all three models read:

```bash
python3 scripts/prepare_dataset.py --source-root split_pdbs --output-root data
```

This writes `data/` and prints how many structures and waters each split contains. Only water
oxygens with a B-factor below 40 are kept as reference waters. The script needs no extra
packages.

### 5. Make a short trial run first

A full training takes a long time, so first check that every stage works. Prepare a tiny copy of
the data with a handful of structures per split (the checks of this repository used 6 / 4 / 3)
and train for one epoch into a separate output folder:

```bash
python3 scripts/prepare_dataset.py --source-root split_pdbs_small --output-root data_trial

export DATA_ROOT=data_trial OUT_ROOT=outputs_trial
SCORE_EPOCHS=1 CONFIDENCE_EPOCHS=1 MODE=original    scripts/train_superwater.sh
MODE=original    scripts/evaluate_superwater.sh
SCORE_EPOCHS=1 CONFIDENCE_EPOCHS=1 MODE=amino_prior scripts/train_superwater.sh
MODE=amino_prior scripts/evaluate_superwater.sh
unset DATA_ROOT OUT_ROOT
```

For the other models, keep the `export` and `unset` lines and replace the four lines between them:

```bash
# WatGNN
EPOCHS=1 MODE=original    scripts/train_watgnn.sh
MODE=original    scripts/evaluate_watgnn.sh
EPOCHS=1 MODE=amino_prior scripts/train_watgnn.sh
MODE=amino_prior scripts/evaluate_watgnn.sh

# WaterFlow (one command runs training and evaluation)
EPOCHS=1 CONFIDENCE_EPOCHS=1 BATCH_SIZE=2 CONFIDENCE_BATCH_SIZE=2 MODE=original    scripts/train_waterflow.sh --stage all
EPOCHS=1 CONFIDENCE_EPOCHS=1 BATCH_SIZE=2 CONFIDENCE_BATCH_SIZE=2 MODE=amino_prior scripts/train_waterflow.sh --stage all
```

The trial only shows that the pipeline runs; its metrics mean nothing. Keep trial and real runs
in different output folders, because later stages reuse cached files of earlier ones. Delete
`data_trial/` and `outputs_trial/` afterwards.

`MODE=original scripts/...` is ordinary shell syntax: a setting written in front of a command
applies to that command only.

### 6. Train

```bash
MODE=original    scripts/train_superwater.sh
MODE=amino_prior scripts/train_superwater.sh
```

Training runs in the foreground and prints its progress. For long runs use `tmux`, `screen` or
`nohup` so that it survives a closed terminal. Choose the GPU with `CUDA_VISIBLE_DEVICES=0`.

### 7. Evaluate and read the result

```bash
MODE=original    scripts/evaluate_superwater.sh
MODE=amino_prior scripts/evaluate_superwater.sh
```

Evaluation predicts waters for the test structures and compares them with the reference waters.
A predicted water counts as correct when it is matched, one to one, to a reference water within
the cutoff distance. Each model writes a JSON file:

| Model | Metrics file (under `outputs/`) | Where the test-set numbers are |
|---|---|---|
| SuperWater | `superwater_<run>/metrics_test_cap0p05.json` | `summary` → `precision@2.5`, `recall@2.5`, `f1@2.5` |
| WatGNN | `watgnn_<run>_per_residue/eval_best/metrics_summary.json` | `test_with_water` → `precision_2p5`, `recall_2p5`, `f1_2p5` |
| WaterFlow | `waterflow_<run>/evaluation/metrics_summary.json` | `thresholds` → `0.5` → `test` → `common_with_water` → `precision_2p5`, `recall_2p5`, `f1_2p5` |

`<run>` is `original`, `amino_prior_pdb` or `amino_prior_md` (mode plus prior checkpoint), so the
runs never overwrite each other. `2p5` means the 2.5 A cutoff; the files also hold 1.0-3.0 A.
For example, to print precision, recall and F1 of the SuperWater `original` run:

```bash
python3 -c "import json; m = json.load(open('outputs/superwater_original/metrics_test_cap0p05.json'))['summary']; print(m['precision@2.5'], m['recall@2.5'], m['f1@2.5'])"
```

## Settings

Settings are passed as environment variables in front of a script.

| Variable | Values | Default |
|---|---|---|
| `MODE` | `original`, `amino_prior` | `original` |
| `AMINO_MODEL` | `pdb` (`amino_model.pt`, trained on crystallographic waters), `md` (`amino_model_md.pt`, trained on MD hydration data) | `pdb` |
| `DATA_ROOT` | prepared dataset | `data/` |
| `OUT_ROOT` | checkpoints, caches, predictions, metrics | `outputs/` |
| `PYTHON` | interpreter of the model's environment | `.venv-<model>/bin/python` if present, otherwise `python` |
| `DEVICE` | `cuda`, `cpu` | `cuda` |

`AMINO_MODEL` only matters with `MODE=amino_prior`, for example
`MODE=amino_prior AMINO_MODEL=md scripts/train_watgnn.sh`. Use the same values for training and
for evaluation. `AMINO_MODEL_PATH=/path/to/checkpoint.pt` selects any other checkpoint of the same
network. The scripts can be called from any directory.

## Model details

### SuperWater

```bash
MODE=original    scripts/train_superwater.sh     # ESM-2 embeddings, score model, confidence model
MODE=original    scripts/evaluate_superwater.sh  # test-set sampling, clustering, metrics

MODE=amino_prior scripts/train_superwater.sh
MODE=amino_prior scripts/evaluate_superwater.sh
```

- Settings: all-atom model, hydrogens removed, 20 reverse-diffusion steps, 15 water samples per
  residue, 300 score-model epochs and 50 confidence-model epochs (`SCORE_EPOCHS`, `CONFIDENCE_EPOCHS`).
- The score model is trained with the denoising objective, which does not use the starting
  positions. `MODE` therefore changes (i) where sampling starts and (ii) the samples on which the
  confidence model is trained. To reuse one score model for both modes, pass
  `SCORE_MODEL_DIR=outputs/superwater_original/models/water_score` to both scripts of the second run.
- `CAPS="0.05 0.1"` lists the confidence cutoffs evaluated; one metrics file is written per
  cutoff. The cutoff is post-processing only.
- Training needs a CUDA GPU (the upstream validation loop does not run on CPU) and
  torch-geometric 2.6, as pinned in `requirements-superwater.txt`; version 2.8 fails at start-up.
- Sampling places 15 waters per residue in one graph, so GPU memory grows with protein size.
  In a small test, `amino_prior` sampling exceeded a 20 GB limit on structures that `original`
  sampled within it.

### WatGNN

```bash
MODE=original    scripts/train_watgnn.sh
MODE=original    scripts/evaluate_watgnn.sh   # evaluates best.pt (lowest validation loss)

MODE=amino_prior scripts/train_watgnn.sh
MODE=amino_prior scripts/evaluate_watgnn.sh
```

`PROBES` sets the number of probes and must be the same for training and evaluation:

| `PROBES` | `MODE=original` | `MODE=amino_prior` |
|---|---|---|
| `per_residue` (default) | four grid probes per residue, taken at evenly spaced indices of the residue's grid probes | the four highest-scoring prior positions per residue |
| `per_atom` | upstream WatGNN grid: four probes per polar atom | the same number of probes per residue as the grid, filled with the highest-scoring prior positions |

- Defaults: 150 epochs, batch size 1, seed 42, Adam (lr 0.001), exponential decay 0.99 per epoch,
  early-stopping patience 30. Override with `EPOCHS`, `BATCH_SIZE`, `SEED`, `EARLY_STOP_PATIENCE`.
- `MODE=random_gaussian` is a control with four probes per residue drawn from a Gaussian around the
  protein (`PROBES=per_residue` only).
- Runs are written to `outputs/watgnn_<run>_<PROBES>/`. In the metrics file, `test` covers every
  test structure; `test_with_water` covers the structures with at least one reference water, the
  set shared with the other two models.

<a id="label-rule"></a>
**Label rule.** Grid probes keep the upstream WatGNN labels, which are defined per atom grid cell.
Prior and Gaussian probes are not tied to a grid cell, so they are labelled by distance instead:
a probe is positive if its nearest reference water is within 2.5 A
(`AMINO_PRIOR_LABEL_CUTOFF`, `RANDOM_PROBE_LABEL_CUTOFF`), and the water-water channel is empty.

### WaterFlow

```bash
MODE=original    scripts/train_waterflow.sh --stage all   # prepare, ESM3 embeddings, flow, candidates, confidence, evaluate
MODE=amino_prior scripts/train_waterflow.sh --stage all
```

- Without `--stage all` the pipeline stops after confidence training; `scripts/evaluate_waterflow.sh`
  evaluates a finished run. Single stages: `--stage prepare | embeddings | flow | candidates | confidence | evaluate`.
  `--dry-run` prints the commands; `--stage flow --resume` continues an interrupted flow training.
- Defaults: flow 200 epochs, confidence 50 epochs, early-stopping patience 30, seed 42, 8 samples
  per residue and 20 Euler steps at evaluation, confidence threshold 0.5. Override with `EPOCHS`,
  `CONFIDENCE_EPOCHS`, `BATCH_SIZE`, `CONFIDENCE_BATCH_SIZE`.
- The pipeline trains the confidence model with the official soft 0.5-1.5 A distance target.
  To train it with a 2.5 A binary target instead, on the same flow model and candidates:

  ```bash
  MODE=original scripts/retrain_waterflow_confidence.sh
  MODE=original RUN_DIR=outputs/waterflow_original_confidence2p5_hard scripts/evaluate_waterflow.sh
  ```

  and likewise for `MODE=amino_prior`. `ACCEPT_RADIUS` and `LABEL_MODE=hard|soft` change the target.
- `--sampling-strategy scaled_gaussian` (with `MODE=original`) is a control that starts the flow
  from a Gaussian scaled to the protein instead of `uniform_ball`.
- The metrics are reported for all structures (`all`) and for the structures with at least one
  reference water (`common_with_water`).

## Installation notes

- The pinned builds are for Linux x86-64 with CUDA (SuperWater: CUDA 11.8; WatGNN: PyTorch CUDA
  12.8 and DGL CUDA 12.1; WaterFlow: CUDA 12.6). The PyTorch wheels bundle the CUDA libraries.
  On other platforms the PyTorch, DGL and PyG builds have to be changed to matching ones.
- **WatGNN, DGL.** The CUDA build of DGL 1.1.3 is only distributed through the DGL wheel index
  (`data.dgl.ai`). If that index cannot be reached, install the CPU build from PyPI as described
  at the top of `requirements-watgnn.txt` and run the WatGNN scripts with `DEVICE=cpu`.
- **WaterFlow, GLIBC.** The prebuilt `torch-scatter` / `torch-cluster` wheels need GLIBC 2.32 or
  newer (for example Ubuntu 22.04; check with `ldd --version`). On an older system, build the same
  versions from source after installing the requirements file (needs a C++ compiler):

  ```bash
  .venv-waterflow/bin/pip install setuptools wheel
  .venv-waterflow/bin/pip install --force-reinstall --no-deps --no-build-isolation \
      --no-binary torch-scatter,torch-cluster torch-scatter==2.1.2 torch-cluster==1.6.3
  ```

  A GPU build also needs the CUDA 12.6 toolkit with `nvcc`; `FORCE_ONLY_CPU=1` builds CPU kernels only.
- **WaterFlow, PyMOL.** WaterFlow imports PyMOL, which needs the system OpenGL library
  (`libGL.so.1`; package `libgl1` on Debian / Ubuntu). See `waterflow/WaterFlow-main/README.md`.
- **WaterFlow, ESM3-open.** The encoder weights are downloaded from Hugging Face through the `esm`
  package into `waterflow/.hf-cache/` on first use; the access and licence terms of ESM3-open
  apply. If the download is refused, accept the model licence on Hugging Face and log in with a
  token first.
- **SuperWater.** The ESM-2 weights (`esm2_t33_650M_UR50D`) are downloaded on first use.
- Two packages are installed from GitHub and need `git`: the SE3Transformer fork used by WatGNN,
  and e3nn 0.5.4 for SuperWater (this version is not on PyPI).

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `Dataset not found at ... (expected a manifests/ directory)` | The prepared dataset is missing. Run `scripts/prepare_dataset.py` (step 4) or point `DATA_ROOT` at it. |
| `Checkpoint not found: ...` | Evaluation was started before training finished, or with a different `MODE` / `AMINO_MODEL` / `OUT_ROOT` than training. |
| `MODE must be "original" or "amino_prior"` | Typing error in `MODE`. |
| pip cannot reach `data.dgl.ai` while installing WatGNN | The DGL wheel index is unavailable. Use the CPU build as described in `requirements-watgnn.txt`. |
| DGL reports that CUDA is not enabled | The CPU build of DGL is installed. Run WatGNN with `DEVICE=cpu`, or install the CUDA build. |
| `GLIBC_2.32' not found (required by .../torch_scatter/...)` | The prebuilt PyG extensions do not match the system. Build them from source (Installation notes, WaterFlow). |
| `ImportError: libGL.so.1` | PyMOL needs the system OpenGL library (Installation notes, WaterFlow). |
| `TypeError: Can't instantiate abstract class NoiseTransform` (SuperWater) | torch-geometric 2.8 is installed. Use the pinned 2.6.1 from `requirements-superwater.txt`. |
| `NotImplementedError` during SuperWater validation | SuperWater training was started on CPU. It needs a GPU. |
| `CUDA out of memory` | SuperWater sampling needs memory in proportion to protein size. Use a GPU with more free memory. |
| `GPU available: False` in step 3 | No NVIDIA driver is visible to PyTorch. Check `nvidia-smi`. |

## Background

### Repository layout

```text
amino_model.py            amino-prior network definition
amino_model.pt            amino prior trained on crystallographic waters   (AMINO_MODEL=pdb)
amino_model_md.pt         amino prior trained on MD hydration data          (AMINO_MODEL=md)
scripts/                  one script per step (prepare data, train, evaluate)
requirements-*.txt        one pinned environment per model
superwater/source/        SuperWater package with the amino-prior option
superwater/evaluate_red30_native.py   metrics for SuperWater predictions
watgnn_upstream/          WatGNN modules with the amino-prior option
watgnn_native/            WatGNN training / evaluation wrapper for this dataset
waterflow/WaterFlow-main/ WaterFlow source tree (four patched files, see below)
waterflow_native/         WaterFlow pipeline, amino-prior adapter and evaluation
WaterFlow-main.zip        unmodified WaterFlow archive, kept as the reference for the patches
common_metrics/           matching and precision / recall / F1 shared by all three models
```

The two checkpoints hold the network weights and the model / candidate configuration only.

### Prepared data layout

`scripts/prepare_dataset.py` writes:

```text
data/
  manifests/{train,validation,test}.txt             all structure IDs
  manifests/{train,validation,test}_with_water.txt  IDs with at least one reference water
  {train,validation,test}/<ID>/watgnn.pdb           protein chain and crystallographic waters
  superwater_shared/<ID>/<ID>_protein_processed.pdb protein atoms
  superwater_shared/<ID>/<ID>_water.pdb             reference water oxygens
  superwater_shared/<ID>/<ID>_water.mol2            the same waters in MOL2 format
```

Reference waters are water oxygens with a B-factor below 40 in all three models.
SuperWater and WaterFlow read them from `superwater_shared/`; WatGNN applies the same cutoff when it
reads `watgnn.pdb`. Structures without any reference water are not used for training.

### How the prior enters each model

The prior scores up to 128 candidate positions around every residue and refines their
coordinates. Each adapter keeps the highest-scoring positions per residue and hands them to the
model as starting positions (WaterFlow draws the number it needs at random from this pool).

| Model | Adapter | Use of the prior positions |
|---|---|---|
| SuperWater | `superwater/source/src/superwater/amino_prior.py` | starting positions of the reverse diffusion, at confidence training and at inference |
| WatGNN | `watgnn_upstream/watgnn_amino_prior.py` | probe nodes of the graph, at training and at inference |
| WaterFlow | `waterflow_native/amino_prior.py` | source samples of the flow, at flow training, candidate generation and inference |

With `MODE=original` the prior adapters are not called: SuperWater draws Gaussian starting
positions, WatGNN builds its grid, and WaterFlow samples its `uniform_ball` prior, as upstream.

### Metrics

`common_metrics/GWGNN/metrics.py` matches predicted and reference waters greedily, one to one, at
1.0, 1.5, 2.0, 2.5 and 3.0 A, and reports micro-averaged precision, recall and F1 (true positives,
false positives and false negatives summed over structures) together with the coordinate error of
the matched pairs. The same code scores all three models.

### Tests

```bash
.venv-watgnn/bin/python -m unittest discover -s watgnn_native/tests

.venv-waterflow/bin/pip install pytest
.venv-waterflow/bin/python -m pytest waterflow_native/tests
```

The tests run on CPU with small synthetic inputs. They check probe budgets and labels, that the
prior stays frozen, checkpoint and resume handling, and that `waterflow/WaterFlow-main/` equals
`WaterFlow-main.zip` plus the patches in `waterflow_native/patches/`.

### Third-party code and changes

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for sources and licences.

| Model | Files added | Files changed |
|---|---|---|
| SuperWater | `amino_prior.py` | `utils/sampling.py`, `utils/parsing.py`, `confidence/dataset.py`, `confidence/train.py`, `inference.py` (the `--proposal_mode` option and its plumbing) |
| WatGNN | `watgnn_amino_prior.py`, `watgnn_residue_grid.py`, `watgnn_random_probe.py` | `watgnn_input_preprocess.py`, `watgnn_models.py`, `watgnn_evaluation.py` (probe-mode switch) |
| WaterFlow | everything in `waterflow_native/` | `scripts/train.py`, `scripts/train_confidence.py`, `scripts/generate_esm_embeddings.py`, `src/flow.py`; exact diffs and reasons in `waterflow_native/patches/` |
