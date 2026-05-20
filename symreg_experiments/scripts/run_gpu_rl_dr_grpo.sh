#!/bin/bash
set -euo pipefail

# Dr.GRPO-style test: GRPO plus a constant-denominator pg_loss reducer.
# DR_GRPO_DENOM defaults inside symreg.dr_grpo to max response length in batch.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
export ALGO=${ALGO:-grpo}
export ENABLE_DR_GRPO=1
export SAVE_ROOT=${SAVE_ROOT:-${ROOT_DIR}/26210880/symreg_experiments/outputs/rl_dr_grpo_${MODEL_NAME}}

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
