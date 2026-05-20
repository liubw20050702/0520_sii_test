#!/bin/bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}
OUT_DIR=${OUT_DIR:-${EXP_DIR}/data/dev}
MODEL_PATH=${MODEL_PATH:-${ROOT_DIR}/public/model/Qwen3-VL-8B-Thinking}
SAMPLES=${SAMPLES:-${ROOT_DIR}/public/data/task/dev/samples.jsonl}

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# export PYTHONPATH="${EXP_DIR}:${ROOT_DIR}/public/slime:${PYTHONPATH:-}"
export PYTHONPATH="${EXP_DIR}:${ROOT_DIR}/26210880/ours_public/slime:${PYTHONPATH:-}"

python "${EXP_DIR}/scripts/build_symreg_data.py" \
  --samples "${SAMPLES}" \
  --out-dir "${OUT_DIR}" \
  ${LIMIT:+--limit "${LIMIT}"}

python "${EXP_DIR}/scripts/reward_selftest.py" \
  --sft-jsonl "${OUT_DIR}/sft_train.jsonl"

python "${EXP_DIR}/scripts/cpu_validate.py" \
  --data-dir "${OUT_DIR}" \
  --model-path "${MODEL_PATH}"

echo "CPU checks passed. Data dir: ${OUT_DIR}"
