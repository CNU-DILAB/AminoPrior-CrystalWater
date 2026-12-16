#!/usr/bin/env bash
# Sample the validation and test sets with a trained WaterFlow run, apply the
# confidence threshold and clustering, and compute the shared metrics.
#
#   RUN_DIR  default: <OUT_ROOT>/waterflow_<mode>. Point it at the output of
#            scripts/retrain_waterflow_confidence.sh to evaluate that model.
#   CONFIDENCE_THRESHOLDS  default: 0.5 (comma-separated list allowed)
#
# Extra arguments are passed to waterflow_native.evaluate.
set -euo pipefail
MODEL_ENV=waterflow
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
source "${ROOT}/scripts/_waterflow_env.sh"
exec "${PYTHON}" -m waterflow_native.evaluate "$@"
