#!/usr/bin/env bash
# Predict the validation and test sets with a trained WatGNN checkpoint and
# compute the shared metrics. Use the same MODE / PROBES as in training.
#
#   CHECKPOINT  default: <RUN_DIR>/best.pt (lowest validation loss)
#   EVAL_DIR    default: <RUN_DIR>/eval_<checkpoint name>
#
# Each checkpoint needs its own EVAL_DIR: the upstream evaluator reuses
# prediction files that already exist in the output directory.
set -euo pipefail
MODEL_ENV=watgnn
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

PROBES="${PROBES:-per_residue}"
RUN_DIR="${RUN_DIR:-${OUT_ROOT}/watgnn_${RUN_TAG}_${PROBES}}"
CHECKPOINT="${CHECKPOINT:-${RUN_DIR}/best.pt}"
EVAL_DIR="${EVAL_DIR:-${RUN_DIR}/eval_$(basename "${CHECKPOINT}" .pt)}"
source "${ROOT}/scripts/_watgnn_probe_args.sh"

if [[ ! -f "${CHECKPOINT}" ]]; then
  printf 'Checkpoint not found: %s\n' "${CHECKPOINT}" >&2
  exit 2
fi

"${PYTHON}" "${TOOLS}/watgnn_native/train_watgnn_pdb.py" \
  --watgnn-source "${TOOLS}/watgnn_upstream" \
  --data-root "${DATA_ROOT}" \
  --run-dir "${EVAL_DIR}" \
  --resume "${CHECKPOINT}" \
  --eval-only \
  --device "${DEVICE}" \
  "${PROBE_ARGS[@]}"

exec "${PYTHON}" "${TOOLS}/watgnn_native/summarize_watgnn_pdb_metrics.py" \
  --run-dir "${EVAL_DIR}" \
  --native-root "${DATA_ROOT}" \
  --out "${EVAL_DIR}/metrics_summary.json" \
  --bcut "${BCUT:-40.0}"
