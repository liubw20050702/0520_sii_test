#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
OUT_DOMAIN_DIR=${OUT_DOMAIN_DIR:-${ROOT_DIR}/26210880/out_of_domain}
OOD_VERSION=${OOD_VERSION:-ood_v2}
SAMPLES=${SAMPLES:-${OUT_DOMAIN_DIR}/output/${OOD_VERSION}/samples.jsonl}
PROMPT=${PROMPT:-${OUT_DOMAIN_DIR}/output/${OOD_VERSION}/sft_rl/prompt.txt}
OUT_DIR=${OUT_DIR:-${OUT_DOMAIN_DIR}/output/${OOD_VERSION}/sft_rl}
IMAGE_ROOT=${IMAGE_ROOT:-}
IMAGE_ROOT_ARG=()

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="${PYTHON}"
elif [[ -x "${ROOT_DIR}/public/conda/eval/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/public/conda/eval/bin/python"
else
  PYTHON_BIN=python
fi

if [[ -n "${IMAGE_ROOT}" ]]; then
  IMAGE_ROOT_ARG=(--image-root "${IMAGE_ROOT}")
fi

"${PYTHON_BIN}" "${OUT_DOMAIN_DIR}/build_sft_rl_from_prompt.py" \
  --samples "${SAMPLES}" \
  --prompt "${PROMPT}" \
  --out-dir "${OUT_DIR}" \
  "${IMAGE_ROOT_ARG[@]}" \
  "$@"
