# SuperWater paths and proposal arguments. Source after _common.sh.
REPO_DIR="${TOOLS}/superwater/source"
DATA_DIR="${DATA_DIR:-${DATA_ROOT}/superwater_shared}"
SPLIT_DIR="${SPLIT_DIR:-${DATA_ROOT}/manifests}"
RUN_ROOT="${RUN_ROOT:-${OUT_ROOT}/superwater_${RUN_TAG}}"
EMBED_DIR="${EMBED_DIR:-${OUT_ROOT}/superwater_esm_embeddings}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/models}"
SCORE_RUN="${SCORE_RUN:-water_score}"
CONF_RUN="${CONF_RUN:-water_confidence}"
if [[ -n "${SCORE_MODEL_DIR:-}" ]]; then
  SCORE_MODEL_DIR="$(realpath -m "${SCORE_MODEL_DIR}")"
fi
for name in DATA_DIR SPLIT_DIR RUN_ROOT EMBED_DIR CACHE_DIR LOG_DIR; do
  printf -v "${name}" '%s' "$(realpath -m "${!name}")"
done
TRAIN_SPLIT="${SPLIT_DIR}/train_with_water.txt"
VAL_SPLIT="${SPLIT_DIR}/validation_with_water.txt"
TEST_SPLIT="${SPLIT_DIR}/test_with_water.txt"

case "${MODE}" in
  original)
    PROPOSAL_ARGS=(--proposal_mode random)
    ;;
  amino_prior)
    PROPOSAL_ARGS=(
      --proposal_mode amino_prior
      --amino_model_path "${AMINO_MODEL_PATH}"
      --amino_model_py "${AMINO_MODEL_PY}"
      --amino_batch_size "${AMINO_BATCH_SIZE:-256}"
    )
    ;;
  *) printf 'MODE must be "original" or "amino_prior", got "%s"\n' "${MODE}" >&2; exit 2 ;;
esac
