# Shared settings for the entry-point scripts. Source this file; do not execute it.
#
#   MODE         baseline | aminoprior             (default: baseline)
#                baseline    each model generates its own candidate positions
#                aminoprior  candidate positions come from the frozen AminoPrior
#   AMINO_MODEL  md                                (AminoPrior weights; used only when MODE=aminoprior)
#   DATA_ROOT    prepared dataset                  (default: <repo>/data/prepared)
#   OUT_ROOT     checkpoints, caches, predictions  (default: <repo>/outputs)
#   PYTHON       interpreter of the model's environment
#                (default: <repo>/.venv-<model>/bin/python if it exists, otherwise python)
#   DEVICE       cuda | cpu                        (default: cuda)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Model code, AminoPrior and the shared metrics live in tools/.
TOOLS="${ROOT}/tools"
MODE="${MODE:-baseline}"
# The model code names the two modes "original" and "amino_prior"; those names
# are still accepted here. RUN_TAG is the name used for output folders.
case "${MODE}" in
  baseline|original)                  MODE=original;    RUN_TAG=baseline ;;
  aminoprior|AminoPrior|amino_prior)  MODE=amino_prior; RUN_TAG=aminoprior ;;
  *)                                  RUN_TAG="${MODE}" ;;
esac
AMINO_MODEL="${AMINO_MODEL:-md}"
# Paths are made absolute because some stages change the working directory.
DATA_ROOT="$(realpath -m "${DATA_ROOT:-${ROOT}/data/prepared}")"
OUT_ROOT="$(realpath -m "${OUT_ROOT:-${ROOT}/outputs}")"
if [[ -z "${PYTHON:-}" ]]; then
  PYTHON=python
  if [[ -n "${MODEL_ENV:-}" && -x "${ROOT}/.venv-${MODEL_ENV}/bin/python" ]]; then
    PYTHON="${ROOT}/.venv-${MODEL_ENV}/bin/python"
  fi
fi
DEVICE="${DEVICE:-cuda}"
AMINO_MODEL_PY="$(realpath -m "${AMINO_MODEL_PY:-${TOOLS}/AminoPrior/amino_model.py}")"

case "${AMINO_MODEL}" in
  md)  : "${AMINO_MODEL_PATH:=${TOOLS}/AminoPrior/amino_model_md.pt}" ;;
  *)   printf 'AMINO_MODEL must be "md", got "%s"\n' "${AMINO_MODEL}" >&2; exit 2 ;;
esac
AMINO_MODEL_PATH="$(realpath -m "${AMINO_MODEL_PATH}")"

# The AminoPrior files must exist before a run starts.
if [[ "${MODE}" == "amino_prior" ]]; then
  for required in "${AMINO_MODEL_PATH}" "${AMINO_MODEL_PY}"; do
    if [[ ! -f "${required}" ]]; then
      printf 'AminoPrior file not found: %s\n' "${required}" >&2
      exit 2
    fi
  done
fi

if [[ ! -d "${DATA_ROOT}/manifests" ]]; then
  printf 'Dataset not found at %s (expected a manifests/ directory).\nRun scripts/prepare_dataset.py or set DATA_ROOT.\n' "${DATA_ROOT}" >&2
  exit 2
fi
