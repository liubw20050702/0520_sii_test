#!/bin/bash
set -euo pipefail

# DAPO-style test: GRPO + over-sampling + non-zero reward-std filter.
# For strict DAPO filtering, set DAPO_MAX_DROPS_BEFORE_KEEP=-1.
# The default budget periodically keeps zero-std groups so smoke tests do not
# hang while the current symreg reward is still sparse.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
export ALGO=${ALGO:-grpo}
export ENABLE_DAPO_FILTER=1
export OVER_SAMPLING_BATCH_SIZE=${OVER_SAMPLING_BATCH_SIZE:-4}
export DAPO_MAX_DROPS_BEFORE_KEEP=${DAPO_MAX_DROPS_BEFORE_KEEP:-8}
export SAVE_ROOT=${SAVE_ROOT:-${ROOT_DIR}/26210880/symreg_experiments/outputs/rl_dapo_${MODEL_NAME}}

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
