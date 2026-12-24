#!/usr/bin/env bash
# Sample the test set with a trained SuperWater score + confidence pair,
# cluster the retained points and compute the shared metrics.
# Use the same MODE (and SCORE_MODEL_DIR, if it was set) as in training.
#
#   CAPS  confidence cutoffs to evaluate (default: "0.05 0.1").
#         The cutoff is post-processing only; it is not a training parameter.
set -euo pipefail
MODEL_ENV=superwater
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
source "${ROOT}/scripts/_superwater_args.sh"

SCORE_DIR="${SCORE_MODEL_DIR:-${LOG_DIR}/${SCORE_RUN}}"
CONF_DIR="${LOG_DIR}/${CONF_RUN}"
for required in "${SCORE_DIR}/best_model.pt" "${CONF_DIR}/best_model.pt"; do
  if [[ ! -f "${required}" ]]; then
    printf 'Checkpoint not found: %s\n' "${required}" >&2
    exit 2
  fi
done

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

for cap in ${CAPS:-0.05 0.1}; do
  tag="${cap/./p}"
  pred_dir="${RUN_ROOT}/predictions_test_cap${tag}"
  "${PYTHON}" -m superwater.inference \
    --original_model_dir "${SCORE_DIR}" \
    --confidence_dir "${CONF_DIR}" \
    --data_dir "${DATA_DIR}" \
    --esm_embeddings_path "${EMBED_DIR}" \
    --split_test "${TEST_SPLIT}" \
    --cache_path "${CACHE_DIR}/inference" \
    --all_atoms --remove_hs \
    --inference_steps 20 --water_ratio 15 --cap "${cap}" \
    --batch_size 1 --batch_size_preprocessing 1 --num_workers "${INFERENCE_WORKERS:-1}" \
    --save_pos --save_pos_path "${pred_dir}" --output_format pdb \
    "${PROPOSAL_ARGS[@]}"

  "${PYTHON}" "${TOOLS}/superwater/evaluate_red30_native.py" \
    --data-root "${DATA_DIR}" \
    --split-manifest "${TEST_SPLIT}" \
    --prediction-root "${pred_dir}" \
    --out "${RUN_ROOT}/metrics_test_cap${tag}.json"
done
