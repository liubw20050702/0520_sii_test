#!/bin/bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
export ALGO=${ALGO:-gspo}
export SAVE_ROOT=${SAVE_ROOT:-${ROOT_DIR}/26210880/symreg_experiments/outputs/rl_gspo_${MODEL_NAME}}

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
