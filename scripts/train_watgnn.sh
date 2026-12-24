#!/usr/bin/env bash
# Train WatGNN from random initialization.
#
#   MODE=original      probes on the upstream atom grid
#   MODE=amino_prior   probes proposed by the frozen amino prior
#   MODE=random_gaussian   control: probes drawn from a Gaussian around the protein
#
#   PROBES=per_residue (default)  four probes per residue
#   PROBES=per_atom               upstream budget: four probes per polar atom
#
# Other variables: EPOCHS (150), BATCH_SIZE (1), SEED (42), EARLY_STOP_PATIENCE (30), RUN_DIR.
set -euo pipefail
MODEL_ENV=watgnn
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

PROBES="${PROBES:-per_residue}"
RUN_DIR="${RUN_DIR:-${OUT_ROOT}/watgnn_${RUN_TAG}_${PROBES}}"
source "${ROOT}/scripts/_watgnn_probe_args.sh"

exec "${PYTHON}" "${TOOLS}/watgnn_native/train_watgnn_pdb.py" \
  --watgnn-source "${TOOLS}/watgnn_upstream" \
  --data-root "${DATA_ROOT}" \
  --run-dir "${RUN_DIR}" \
  --epochs "${EPOCHS:-150}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --seed "${SEED:-42}" \
  --device "${DEVICE}" \
  --early-stop-patience "${EARLY_STOP_PATIENCE:-30}" \
  --early-stop-min-delta "${EARLY_STOP_MIN_DELTA:-0.0}" \
  --skip-eval \
  "${PROBE_ARGS[@]}"
