#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
INPUT=${INPUT:-${ROOT_DIR}/26210880/0518_dataBuilder_liubw/in_domain/output/ind_v4/sft_rl/sft_train.jsonl}
OUT_DIR=${OUT_DIR:-${ROOT_DIR}/26210880/data_indomain_cot}
MODEL_PATH=${MODEL_PATH:-${ROOT_DIR}/26210880/ours_public/Qwen3.6-35B-A3B-FP8}
BACKEND=${BACKEND:-template}
TP_SIZE=${TP_SIZE:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_TOKENS=${MAX_TOKENS:-16384}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.7}
KV_CACHE_MEMORY_BYTES=${KV_CACHE_MEMORY_BYTES:-}
LIMIT_ARG=()
KV_CACHE_ARG=()

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="${PYTHON}"
elif [[ -x "${ROOT_DIR}/public/conda/eval/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/public/conda/eval/bin/python"
else
  PYTHON_BIN=python
fi

if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARG=(--limit "${LIMIT}")
fi

if [[ -n "${KV_CACHE_MEMORY_BYTES:-}" ]]; then
  KV_CACHE_ARG=(--kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}")
fi

"${PYTHON_BIN}" "${OUT_DIR}/add_cot_sft.py" \
  --input "${INPUT}" \
  --out-dir "${OUT_DIR}" \
  --backend "${BACKEND}" \
  --model-path "${MODEL_PATH}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-tokens "${MAX_TOKENS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  "${KV_CACHE_ARG[@]}" \
  --sleep "${SLEEP_SECONDS:-0}" \
  --progress "${PROGRESS:-50}" \
  "${LIMIT_ARG[@]}" \
  "$@"
