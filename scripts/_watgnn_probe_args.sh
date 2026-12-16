# Translate MODE / PROBES into WatGNN probe arguments. Source after _common.sh.
case "${PROBES}" in
  per_residue|per_atom) ;;
  *) printf 'PROBES must be "per_residue" or "per_atom", got "%s"\n' "${PROBES}" >&2; exit 2 ;;
esac

case "${MODE}" in
  original)
    if [[ "${PROBES}" == "per_residue" ]]; then
      PROBE_ARGS=(--probe-mode grid_residue --grid-probes-per-residue "${PROBES_PER_RESIDUE:-4}")
    else
      PROBE_ARGS=(--probe-mode grid)
    fi
    ;;
  amino_prior)
    PROBE_ARGS=(
      --probe-mode amino_prior
      --amino-model-path "${AMINO_MODEL_PATH}"
      --amino-model-py "${AMINO_MODEL_PY}"
      --amino-prior-device "${AMINO_PRIOR_DEVICE:-auto}"
      --amino-prior-batch-size "${AMINO_PRIOR_BATCH_SIZE:-128}"
      --amino-prior-label-cutoff "${AMINO_PRIOR_LABEL_CUTOFF:-2.5}"
    )
    if [[ "${PROBES}" == "per_residue" ]]; then
      PROBE_ARGS+=(--amino-prior-count-mode residue --amino-prior-probes-per-residue "${PROBES_PER_RESIDUE:-4}")
    else
      PROBE_ARGS+=(--amino-prior-count-mode match_grid)
    fi
    ;;
  random_gaussian)
    if [[ "${PROBES}" != "per_residue" ]]; then
      printf 'MODE=random_gaussian supports PROBES=per_residue only\n' >&2; exit 2
    fi
    PROBE_ARGS=(
      --probe-mode random_gaussian
      --random-probes-per-residue "${PROBES_PER_RESIDUE:-4}"
      --random-probe-sigma "${RANDOM_PROBE_SIGMA:-0}"
      --random-probe-label-cutoff "${RANDOM_PROBE_LABEL_CUTOFF:-2.5}"
    )
    ;;
  *) printf 'MODE must be "original", "amino_prior" or "random_gaussian", got "%s"\n' "${MODE}" >&2; exit 2 ;;
esac
