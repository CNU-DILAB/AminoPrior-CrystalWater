# Shared settings for the entry-point scripts. Source this file; do not execute it.
#
#   MODE         original | amino_prior            (default: original)
#   AMINO_MODEL  pdb | md                          (default: pdb; used only when MODE=amino_prior)
#   DATA_ROOT    prepared dataset                  (default: <repo>/data)
#   OUT_ROOT     checkpoints, caches, predictions  (default: <repo>/outputs)
#   PYTHON       interpreter of the model's environment
#                (default: <repo>/.venv-<model>/bin/python if it exists, otherwise python)
#   DEVICE       cuda | cpu                        (default: cuda)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${MODE:-original}"
AMINO_MODEL="${AMINO_MODEL:-pdb}"
# Paths are made absolute because some stages change the working directory.
DATA_ROOT="$(realpath -m "${DATA_ROOT:-${ROOT}/data}")"
OUT_ROOT="$(realpath -m "${OUT_ROOT:-${ROOT}/outputs}")"
if [[ -z "${PYTHON:-}" ]]; then
  PYTHON=python
  if [[ -n "${MODEL_ENV:-}" && -x "${ROOT}/.venv-${MODEL_ENV}/bin/python" ]]; then
    PYTHON="${ROOT}/.venv-${MODEL_ENV}/bin/python"
  fi
fi
DEVICE="${DEVICE:-cuda}"
AMINO_MODEL_PY="$(realpath -m "${AMINO_MODEL_PY:-${ROOT}/amino_model.py}")"

case "${AMINO_MODEL}" in
  pdb) : "${AMINO_MODEL_PATH:=${ROOT}/amino_model.pt}" ;;
  md)  : "${AMINO_MODEL_PATH:=${ROOT}/amino_model_md.pt}" ;;
  *)   printf 'AMINO_MODEL must be "pdb" or "md", got "%s"\n' "${AMINO_MODEL}" >&2; exit 2 ;;
esac
AMINO_MODEL_PATH="$(realpath -m "${AMINO_MODEL_PATH}")"

# Run directories are separated by mode, and by prior checkpoint in amino_prior mode.
RUN_TAG="${MODE}"
if [[ "${MODE}" == "amino_prior" ]]; then
  RUN_TAG="amino_prior_${AMINO_MODEL}"
  for required in "${AMINO_MODEL_PATH}" "${AMINO_MODEL_PY}"; do
    if [[ ! -f "${required}" ]]; then
      printf 'Amino-prior file not found: %s\n' "${required}" >&2
      exit 2
    fi
  done
fi

if [[ ! -d "${DATA_ROOT}/manifests" ]]; then
  printf 'Dataset not found at %s (expected a manifests/ directory).\nRun scripts/prepare_dataset.py or set DATA_ROOT.\n' "${DATA_ROOT}" >&2
  exit 2
fi
