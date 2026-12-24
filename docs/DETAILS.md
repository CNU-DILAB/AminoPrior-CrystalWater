# 📖 Detailed guide

This page holds the details left out of the [README](../README.md).

Contents:
[Check the installation](#check-the-installation) ·
[Short trial run](#short-trial-run) ·
[Model details](#model-details) ·
[Installation notes](#installation-notes) ·
[Troubleshooting](#troubleshooting) ·
[Background](#background)

## Check the installation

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

## Short trial run

A full training takes a long time, so first check that every stage works. Prepare a tiny copy of
the data with a handful of structures per split (the checks of this repository used 6 / 4 / 3)
and train for one epoch into a separate output folder:

```bash
python3 scripts/prepare_dataset.py --source-root split_pdbs_small --output-root data/prepared_trial

export DATA_ROOT=data/prepared_trial OUT_ROOT=outputs_trial
SCORE_EPOCHS=1 CONFIDENCE_EPOCHS=1 MODE=baseline   scripts/train_superwater.sh
MODE=baseline   scripts/evaluate_superwater.sh
SCORE_EPOCHS=1 CONFIDENCE_EPOCHS=1 MODE=aminoprior scripts/train_superwater.sh
MODE=aminoprior scripts/evaluate_superwater.sh
unset DATA_ROOT OUT_ROOT
```

For the other models, keep the `export` and `unset` lines and replace the four lines between them:

```bash
# WatGNN
EPOCHS=1 MODE=baseline   scripts/train_watgnn.sh
MODE=baseline   scripts/evaluate_watgnn.sh
EPOCHS=1 MODE=aminoprior scripts/train_watgnn.sh
MODE=aminoprior scripts/evaluate_watgnn.sh

# WaterFlow (one command runs training and evaluation)
EPOCHS=1 CONFIDENCE_EPOCHS=1 BATCH_SIZE=2 CONFIDENCE_BATCH_SIZE=2 MODE=baseline   scripts/train_waterflow.sh --stage all
EPOCHS=1 CONFIDENCE_EPOCHS=1 BATCH_SIZE=2 CONFIDENCE_BATCH_SIZE=2 MODE=aminoprior scripts/train_waterflow.sh --stage all
```

The trial only shows that the pipeline runs; its metrics mean nothing. Keep trial and real runs
in different output folders, because later stages reuse cached files of earlier ones. Delete
`data/prepared_trial/` and `outputs_trial/` afterwards.

`MODE=baseline scripts/...` is ordinary shell syntax: a setting written in front of a command
applies to that command only.

## Model details

### SuperWater

```bash
MODE=baseline   scripts/train_superwater.sh     # ESM-2 embeddings, score model, confidence model
MODE=baseline   scripts/evaluate_superwater.sh  # test-set sampling, clustering, metrics

MODE=aminoprior scripts/train_superwater.sh
MODE=aminoprior scripts/evaluate_superwater.sh
```

- Settings: all-atom model, hydrogens removed, 20 reverse-diffusion steps, 15 water samples per
  residue, 300 score-model epochs and 50 confidence-model epochs (`SCORE_EPOCHS`, `CONFIDENCE_EPOCHS`).
- The score model is trained with the denoising objective, which does not use the starting
  positions. `MODE` therefore changes (i) where sampling starts and (ii) the samples on which the
  confidence model is trained. To reuse one score model for both pipelines, pass
  `SCORE_MODEL_DIR=outputs/superwater_baseline/models/water_score` to both scripts of the second run.
- `CAPS="0.05 0.1"` lists the confidence cutoffs evaluated; one metrics file is written per
  cutoff. The cutoff is post-processing only.
- Training needs a CUDA GPU (the upstream validation loop does not run on CPU) and
  torch-geometric 2.6, as pinned in `requirements-superwater.txt`; version 2.8 fails at start-up.
- Sampling places 15 waters per residue in one graph, so GPU memory grows with protein size.
  In a small test, AminoPrior-based sampling exceeded a 20 GB limit on structures that the
  baseline sampled within it.

### WatGNN

```bash
MODE=baseline   scripts/train_watgnn.sh
MODE=baseline   scripts/evaluate_watgnn.sh   # evaluates best.pt (lowest validation loss)

MODE=aminoprior scripts/train_watgnn.sh
MODE=aminoprior scripts/evaluate_watgnn.sh
```

`PROBES` sets the number of probes and must be the same for training and evaluation:

| `PROBES` | `MODE=baseline` | `MODE=aminoprior` |
|---|---|---|
| `per_residue` (default) | four grid probes per residue, taken at evenly spaced indices of the residue's grid probes | the four highest-scoring AminoPrior positions per residue |
| `per_atom` | upstream WatGNN grid: four probes per polar atom | the same number of probes per residue as the grid, filled with the highest-scoring AminoPrior positions |

- Defaults: 150 epochs, batch size 1, seed 42, Adam (lr 0.001), exponential decay 0.99 per epoch,
  early-stopping patience 30. Override with `EPOCHS`, `BATCH_SIZE`, `SEED`, `EARLY_STOP_PATIENCE`.
- `MODE=random_gaussian` is a control with four probes per residue drawn from a Gaussian around the
  protein (`PROBES=per_residue` only).
- Runs are written to `outputs/watgnn_<run>_<PROBES>/`. In the metrics file, `test` covers every
  test structure; `test_with_water` covers the structures with at least one reference water, the
  set shared with the other two models.

<a id="label-rule"></a>
**Label rule.** Grid probes keep the upstream WatGNN labels, which are defined per atom grid cell.
AminoPrior and Gaussian probes are not tied to a grid cell, so they are labelled by distance instead:
a probe is positive if its nearest reference water is within 2.5 A
(`AMINO_PRIOR_LABEL_CUTOFF`, `RANDOM_PROBE_LABEL_CUTOFF`), and the water-water channel is empty.

### WaterFlow

```bash
MODE=baseline   scripts/train_waterflow.sh --stage all   # prepare, ESM3 embeddings, flow, candidates, confidence, evaluate
MODE=aminoprior scripts/train_waterflow.sh --stage all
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
  MODE=baseline scripts/retrain_waterflow_confidence.sh
  MODE=baseline RUN_DIR=outputs/waterflow_baseline_confidence2p5_hard scripts/evaluate_waterflow.sh
  ```

  and likewise for `MODE=aminoprior`. `ACCEPT_RADIUS` and `LABEL_MODE=hard|soft` change the target.
- `--sampling-strategy scaled_gaussian` (with `MODE=baseline`) is a control that starts the flow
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
  (`libGL.so.1`; package `libgl1` on Debian / Ubuntu). See `tools/waterflow/WaterFlow-main/README.md`.
- **WaterFlow, ESM3-open.** The encoder weights are downloaded from Hugging Face through the `esm`
  package into `tools/waterflow/.hf-cache/` on first use; the access and licence terms of ESM3-open
  apply. If the download is refused, accept the model licence on Hugging Face and log in with a
  token first.
- **SuperWater.** The ESM-2 weights (`esm2_t33_650M_UR50D`) are downloaded on first use.
- Two packages are installed from GitHub and need `git`: the SE3Transformer fork used by WatGNN,
  and e3nn 0.5.4 for SuperWater (this version is not on PyPI).

### Using conda instead of venv

If `python3.11` is not installed, conda can provide it. Then the scripts use the active
environment:

```bash
conda create -n superwater python=3.11 -y
conda activate superwater
pip install -r requirements-superwater.txt
```

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `Dataset not found at ... (expected a manifests/ directory)` | The prepared dataset is missing. Run `scripts/prepare_dataset.py` (see the README) or point `DATA_ROOT` at it. |
| `Checkpoint not found: ...` | Evaluation was started before training finished, or with a different `MODE` / `AMINO_MODEL` / `OUT_ROOT` than training. |
| `MODE must be "baseline" or "aminoprior"` | Typing error in `MODE`. |
| `Permission denied` when starting a script | The script lost its executable flag. Run it through bash, for example `MODE=baseline bash scripts/train_superwater.sh`. |
| `AminoPrior file not found: ...` | `tools/AminoPrior/amino_model_md.pt` or `amino_model.py` is missing, or `AMINO_MODEL_PATH` points elsewhere. |
| pip cannot reach `data.dgl.ai` while installing WatGNN | The DGL wheel index is unavailable. Use the CPU build as described in `requirements-watgnn.txt`. |
| DGL reports that CUDA is not enabled | The CPU build of DGL is installed. Run WatGNN with `DEVICE=cpu`, or install the CUDA build. |
| `GLIBC_2.32' not found (required by .../torch_scatter/...)` | The prebuilt PyG extensions do not match the system. Build them from source (Installation notes, WaterFlow). |
| `ImportError: libGL.so.1` | PyMOL needs the system OpenGL library (Installation notes, WaterFlow). |
| `TypeError: Can't instantiate abstract class NoiseTransform` (SuperWater) | torch-geometric 2.8 is installed. Use the pinned 2.6.1 from `requirements-superwater.txt`. |
| `NotImplementedError` during SuperWater validation | SuperWater training was started on CPU. It needs a GPU. |
| `CUDA out of memory` | SuperWater sampling needs memory in proportion to protein size. Use a GPU with more free memory. |
| `GPU available: False` in the installation check | No NVIDIA driver is visible to PyTorch. Check `nvidia-smi`. |

## Background

### Repository layout

```text
data/                     dataset description and ID lists; prepared data goes to data/prepared/
results/                  per-protein results of the paper and their summary
scripts/                  one script per step (prepare data, train, evaluate, summarize results)
tools/                    model code
  AminoPrior/
    amino_model.py        AminoPrior network definition
    amino_model_md.pt     AminoPrior weights, trained on MD hydration data
  common_metrics/         matching and precision / recall / F1 shared by all three models
  superwater/source/      SuperWater package with the AminoPrior option
  superwater/evaluate_predictions.py    metrics for SuperWater predictions
  watgnn_upstream/        WatGNN modules with the AminoPrior option
  watgnn_native/          WatGNN training / evaluation wrapper for this dataset
  waterflow/WaterFlow-main/   WaterFlow source tree (four patched files, see below)
  waterflow_native/       WaterFlow pipeline, AminoPrior adapter and evaluation
requirements-*.txt        one pinned environment per model
```

The checkpoint holds the network weights and the model / candidate configuration only.

### Prepared data layout

`scripts/prepare_dataset.py` writes:

```text
data/prepared/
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

### How AminoPrior enters each model

AminoPrior scores up to 128 candidate positions around every residue and refines their
coordinates. Each adapter keeps the highest-scoring positions per residue and hands them to the
model as starting positions (WaterFlow draws the number it needs at random from this pool).

| Model | Adapter | Use of the AminoPrior positions |
|---|---|---|
| SuperWater | `tools/superwater/source/src/superwater/amino_prior.py` | starting positions of the reverse diffusion, at confidence training and at inference |
| WatGNN | `tools/watgnn_upstream/watgnn_amino_prior.py` | probe nodes of the graph, at training and at inference |
| WaterFlow | `tools/waterflow_native/amino_prior.py` | source samples of the flow, at flow training, candidate generation and inference |

With `MODE=baseline` the AminoPrior adapters are not called: SuperWater draws Gaussian starting
positions, WatGNN builds its grid, and WaterFlow samples its `uniform_ball` distribution, as
upstream.

### Names used inside the code

Inside the model code the AminoPrior option is called `amino_prior` (for example
`--proposal_mode amino_prior` and `--probe-mode amino_prior`), and the WaterFlow pipeline calls
the baseline `original`. The scripts translate `MODE` into these names, so they also appear in
the files a run writes. `MODE=original` and `MODE=amino_prior` are still accepted.

### Metrics

`tools/common_metrics/water_metrics/metrics.py` matches predicted and reference waters greedily, one to one, at
1.0, 1.5, 2.0, 2.5 and 3.0 A, and reports micro-averaged precision, recall and F1 (true positives,
false positives and false negatives summed over structures) together with the coordinate error of
the matched pairs. The same code scores all three models.

### Tests

```bash
cd tools
../.venv-watgnn/bin/python -m unittest discover -s watgnn_native/tests

../.venv-waterflow/bin/pip install pytest
../.venv-waterflow/bin/python -m pytest waterflow_native/tests
```

The tests run on CPU with small synthetic inputs. They check probe budgets and labels, that
AminoPrior stays frozen, and checkpoint and resume handling. One further test compares
`tools/waterflow/WaterFlow-main/` with the unmodified WaterFlow archive plus the patches in
`tools/waterflow_native/patches/`; the archive is not part of this repository, so that test is
skipped unless `WaterFlow-main.zip` is placed in `tools/`.

### Third-party code and changes

See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for sources and licences.

| Model | Files added | Files changed |
|---|---|---|
| SuperWater | `amino_prior.py` | `utils/sampling.py`, `utils/parsing.py`, `confidence/dataset.py`, `confidence/train.py`, `inference.py` (the `--proposal_mode` option and its plumbing) |
| WatGNN | `watgnn_amino_prior.py`, `watgnn_residue_grid.py`, `watgnn_random_probe.py` | `watgnn_input_preprocess.py`, `watgnn_models.py`, `watgnn_evaluation.py` (probe-mode switch) |
| WaterFlow | everything in `tools/waterflow_native/` | `scripts/train.py`, `scripts/train_confidence.py`, `scripts/generate_esm_embeddings.py`, `src/flow.py`; exact diffs and reasons in `tools/waterflow_native/patches/` |
