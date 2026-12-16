#!/usr/bin/env bash
# Train SuperWater: ESM-2 embeddings -> score model -> confidence model.
#
#   MODE=original      reverse diffusion starts from N(0, sigma_max^2 I)
#   MODE=amino_prior   reverse diffusion starts from the frozen amino prior
#
# The score model is trained with the denoising objective, which does not use
# the starting positions, so MODE only affects the samples on which the
# confidence model is trained. Set SCORE_MODEL_DIR to an existing score-model
# directory (best_model.pt + model_parameters.yml) to skip score training.
#
# Other variables: RUN_ROOT, EMBED_DIR, SCORE_EPOCHS (300), CONFIDENCE_EPOCHS (50).
set -euo pipefail
MODEL_ENV=superwater
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
source "${ROOT}/scripts/_superwater_args.sh"

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${RUN_ROOT}" "${EMBED_DIR}" "${CACHE_DIR}" "${LOG_DIR}"

missing_embeddings=0
while IFS= read -r pid; do
  if [[ -n "${pid}" && ! -f "${EMBED_DIR}/${pid}_chain_0.pt" ]]; then
    missing_embeddings=1
    break
  fi
done < <(cat "${TRAIN_SPLIT}" "${VAL_SPLIT}" "${TEST_SPLIT}")
if [[ "${missing_embeddings}" -eq 1 ]]; then
  "${PYTHON}" -m superwater.embed --data_dir "${DATA_DIR}" --out_dir "${EMBED_DIR}"
fi

if [[ -n "${SCORE_MODEL_DIR:-}" ]]; then
  if [[ ! -f "${SCORE_MODEL_DIR}/best_model.pt" || ! -f "${SCORE_MODEL_DIR}/model_parameters.yml" ]]; then
    printf 'SCORE_MODEL_DIR must contain best_model.pt and model_parameters.yml: %s\n' "${SCORE_MODEL_DIR}" >&2
    exit 2
  fi
  SCORE_DIR="${SCORE_MODEL_DIR}"
else
  # --num_workers 1 avoids a fork/cache deadlock in the upstream preprocessing;
  # it changes data-preparation parallelism only.
  "${PYTHON}" -m superwater.train \
    --run_name "${SCORE_RUN}" \
    --data_dir "${DATA_DIR}" \
    --esm_embeddings_path "${EMBED_DIR}" \
    --split_train "${TRAIN_SPLIT}" \
    --split_val "${VAL_SPLIT}" \
    --split_test "${TEST_SPLIT}" \
    --log_dir "${LOG_DIR}" \
    --cache_path "${CACHE_DIR}/score" \
    --all_atoms --remove_hs \
    --receptor_radius 15 --c_alpha_max_neighbors 24 \
    --ns 24 --nv 6 --num_conv_layers 3 \
    --distance_embed_dim 64 --cross_distance_embed_dim 64 --sigma_embed_dim 64 \
    --tr_sigma_min 0.1 --tr_sigma_max 30 \
    --scale_by_sigma --dynamic_max_cross \
    --lr 1e-3 --batch_size 8 --n_epochs "${SCORE_EPOCHS:-300}" \
    --scheduler plateau --scheduler_patience 30 --dropout 0.1 \
    --use_ema --cudnn_benchmark --test_sigma_intervals \
    --num_workers 1 --num_dataloader_workers 10
  SCORE_DIR="${LOG_DIR}/${SCORE_RUN}"
fi

"${PYTHON}" -m superwater.confidence.train \
  --original_model_dir "${SCORE_DIR}" \
  --run_name "${CONF_RUN}" \
  --data_dir "${DATA_DIR}" \
  --esm_embeddings_path "${EMBED_DIR}" \
  --split_train "${TRAIN_SPLIT}" \
  --split_val "${VAL_SPLIT}" \
  --split_test "${TEST_SPLIT}" \
  --log_dir "${LOG_DIR}" \
  --cache_path "${CACHE_DIR}/confidence" \
  --all_atoms --remove_hs \
  --ns 24 --nv 6 --num_conv_layers 3 \
  --scale_by_sigma --dynamic_max_cross --dropout 0.1 \
  --inference_steps 20 --water_ratio 15 \
  --lr 1e-3 --batch_size 1 --n_epochs "${CONFIDENCE_EPOCHS:-50}" \
  --running_mode train --mad_prediction \
  --cache_creation_id 1 --cache_ids_to_combine 1 \
  "${PROPOSAL_ARGS[@]}"

printf 'Score model:      %s\nConfidence model: %s\n' "${SCORE_DIR}" "${LOG_DIR}/${CONF_RUN}"
