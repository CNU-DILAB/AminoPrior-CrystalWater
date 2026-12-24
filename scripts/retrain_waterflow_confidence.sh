#!/usr/bin/env bash
# Train a new WaterFlow confidence model with a different distance target,
# reusing the flow model and candidate cache of a finished run unchanged.
# Run scripts/train_waterflow.sh with the same MODE first.
#
#   ACCEPT_RADIUS  2.5 (default)   LABEL_MODE  hard (default) | soft
#   SOURCE_RUN_DIR default: <OUT_ROOT>/waterflow_<mode>
#   RUN_DIR        default: <SOURCE_RUN_DIR>_confidence<radius>_<label mode>  (must not exist)
#
# Extra arguments are passed through (for example --dry-run).
set -euo pipefail
MODEL_ENV=waterflow
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ACCEPT_RADIUS="${ACCEPT_RADIUS:-2.5}"
LABEL_MODE="${LABEL_MODE:-hard}"
SOURCE_RUN_DIR="$(realpath -m "${SOURCE_RUN_DIR:-${OUT_ROOT}/waterflow_${RUN_TAG}}")"
RUN_DIR="${RUN_DIR:-${SOURCE_RUN_DIR}_confidence${ACCEPT_RADIUS/./p}_${LABEL_MODE}}"
source "${ROOT}/scripts/_waterflow_env.sh"

exec "${PYTHON}" -m waterflow_native.retrain_confidence \
  --source-run-dir "${SOURCE_RUN_DIR}" \
  --run-dir "${RUN_DIR}" \
  --accept-radius "${ACCEPT_RADIUS}" \
  --label-mode "${LABEL_MODE}" \
  --device "${DEVICE}" \
  "$@"
