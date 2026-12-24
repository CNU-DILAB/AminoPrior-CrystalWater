#!/usr/bin/env bash
# Train WaterFlow: prepare data -> ESM3 embeddings -> flow model ->
# candidate cache -> confidence model.
#
#   MODE=baseline     flow starts from the official uniform_ball prior
#   MODE=aminoprior   flow starts from the frozen AminoPrior
#
# Extra arguments are passed to the pipeline, for example:
#   --stage all        also evaluate after training
#   --stage flow --resume
#   --dry-run          print the stage commands without running them
#   --sampling-strategy scaled_gaussian   control prior (MODE=baseline only)
#
# This trains the confidence model with the official soft 0.5-1.5 A target.
# For the 2.5 A binary target run scripts/retrain_waterflow_confidence.sh next.
set -euo pipefail
MODEL_ENV=waterflow
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
source "${ROOT}/scripts/_waterflow_env.sh"
exec "${PYTHON}" -m waterflow_native.pipeline "$@"
