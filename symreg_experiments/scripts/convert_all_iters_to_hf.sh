#!/bin/bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
MEGATRON_LM_DIR=${MEGATRON_LM_DIR:-/root/Megatron-LM}
SLIME_DIR=${SLIME_DIR:-${ROOT_DIR}/26210880/ours_public/slime}

INPUT_ROOT=${INPUT_ROOT:?Set INPUT_ROOT to a Megatron checkpoint save root containing iter_* directories}
HF_ROOT=${HF_ROOT:-${INPUT_ROOT}/hf_iters}

if [ ! -d "${INPUT_ROOT}" ]; then
  echo "Missing INPUT_ROOT=${INPUT_ROOT}"
  exit 1
fi

TARGET_ITER=${TARGET_ITER:-7}
TARGET_DIR="${INPUT_ROOT}/iter_$(printf '%07d' "${TARGET_ITER}")"

if [ ! -d "${TARGET_DIR}" ]; then
  echo "Missing target checkpoint directory: ${TARGET_DIR}"
  exit 1
fi

mkdir -p "${HF_ROOT}"

OUTPUT_DIR="${HF_ROOT}/iter_$(printf '%07d' "${TARGET_ITER}")_hf"
echo "Converting ${TARGET_DIR} -> ${OUTPUT_DIR}"
PYTHONPATH="${MEGATRON_LM_DIR}:${SLIME_DIR}:${EXP_DIR}:${ROOT_DIR}/public/slime:${PYTHONPATH:-}" \
MODEL_NAME="${MODEL_NAME}" \
INPUT_DIR="${TARGET_DIR}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
bash "${EXP_DIR}/scripts/convert_latest_to_hf.sh"

echo "Converted iter_${TARGET_ITER} to ${HF_ROOT}"
