# WaterFlow paths and environment. Source after _common.sh.
case "${MODE}" in
  original|amino_prior) ;;
  *) printf 'MODE must be "original" or "amino_prior", got "%s"\n' "${MODE}" >&2; exit 2 ;;
esac

export PROPOSAL_MODE="${MODE}"
export DATA_ROOT DEVICE AMINO_MODEL_PATH AMINO_MODEL_PY
export RUN_DIR="${RUN_DIR:-${OUT_ROOT}/waterflow_${RUN_TAG}}"
# Prepared structures, geometry cache and ESM3 embeddings are shared by all runs.
export PREPARED_DIR="${PREPARED_DIR:-${OUT_ROOT}/waterflow_data}"
# The pipeline runs inside tools/, so paths given relative to the calling
# folder are made absolute first.
RUN_DIR="$(realpath -m "${RUN_DIR}")"
PREPARED_DIR="$(realpath -m "${PREPARED_DIR}")"

# ESM3-open weights are cached inside this folder unless told otherwise.
export HF_HOME="${WATERFLOW_HF_HOME:-${TOOLS}/waterflow/.hf-cache}"
export HF_HUB_CACHE="${WATERFLOW_HF_HUB_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
unset TRANSFORMERS_CACHE
export MPLBACKEND="${MPLBACKEND:-Agg}"

# waterflow_native is imported as a module from tools/.
cd "${TOOLS}"
