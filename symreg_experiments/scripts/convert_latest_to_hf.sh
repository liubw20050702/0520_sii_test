#!/bin/bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
# Old path kept for reference:
# SLIME_DIR=${ROOT_DIR}/public/slime
SLIME_DIR=${ROOT_DIR}/26210880/ours_public/slime
MEGATRON_LM_DIR=${MEGATRON_LM_DIR:-/root/Megatron-LM}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
ORIGIN_HF_DIR=${ORIGIN_HF_DIR:-${ROOT_DIR}/public/model/${MODEL_NAME}}

INPUT_DIR=${INPUT_DIR:?Set INPUT_DIR to the Megatron checkpoint save root or iter_xxxxxxx directory}
OUTPUT_DIR=${OUTPUT_DIR:?Set OUTPUT_DIR to the HuggingFace output directory}
MODE=${MODE:-bridge}

if [ ! -d "${INPUT_DIR}" ]; then
  echo "Missing INPUT_DIR=${INPUT_DIR}"
  exit 1
fi
if [ ! -d "${ORIGIN_HF_DIR}" ]; then
  echo "Missing ORIGIN_HF_DIR=${ORIGIN_HF_DIR}"
  exit 1
fi

if [ -f "${INPUT_DIR}/latest_checkpointed_iteration.txt" ]; then
  ITER=$(cat "${INPUT_DIR}/latest_checkpointed_iteration.txt")
  if [ "${ITER}" = "release" ]; then
    RESOLVED_DIR="${INPUT_DIR}/release"
  else
    RESOLVED_DIR="${INPUT_DIR}/iter_$(printf '%07d' "${ITER}")"
  fi
else
  RESOLVED_DIR="${INPUT_DIR}"
fi

export PYTHONPATH="${MEGATRON_LM_DIR}:${SLIME_DIR}:${PYTHONPATH:-}"

if [ "${MODE}" = "bridge" ]; then
  python3 "${SLIME_DIR}/tools/convert_torch_dist_to_hf_bridge.py" \
    --input-dir "${RESOLVED_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --origin-hf-dir "${ORIGIN_HF_DIR}" \
    --force
else
  python3 "${SLIME_DIR}/tools/convert_torch_dist_to_hf.py" \
    --input-dir "${RESOLVED_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --origin-hf-dir "${ORIGIN_HF_DIR}" \
    --force
fi

echo "HF checkpoint written to ${OUTPUT_DIR}"
