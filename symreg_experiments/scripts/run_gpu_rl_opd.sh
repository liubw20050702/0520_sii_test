#!/bin/bash
set -euo pipefail

# OPD test: on-policy distillation on top of GRPO.
# Default mode uses a Megatron-loaded teacher. Point OPD_TEACHER_LOAD to a
# torch_dist checkpoint, e.g. the SFT output produced by run_gpu_sft.sh.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}
# Must be exported because run_gpu_rl.sh has its own Thinking default.
# Old Thinking default kept for reference:
# export MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
export MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Instruct}
export ALGO=${ALGO:-grpo}
export ENABLE_OPD=1
export OPD_TYPE=${OPD_TYPE:-megatron}
# Old generic teacher default kept for reference:
# export OPD_TEACHER_LOAD=${OPD_TEACHER_LOAD:-${EXP_DIR}/outputs/sft_${MODEL_NAME}}
export OPD_TEACHER_LOAD=${OPD_TEACHER_LOAD:-${EXP_DIR}/outputs/sft_eval100_v3_bsz64_${MODEL_NAME}}
export OPD_KL_COEF=${OPD_KL_COEF:-1.0}

export NUM_GPUS=${NUM_GPUS:-4}
export ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-4}
export TP=${TP:-4}
export ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-4}

export DATA_DIR=${DATA_DIR:-${ROOT_DIR}/26210880/0518_dataBuilder_liubw/in_domain/output/ind_v3/sft_rl}

# One 100-step OPD run with Slime OPD-style effective batch:
# 16 prompts * 4 samples per prompt = 64 responses per update.
export NUM_ROLLOUT=${NUM_ROLLOUT:-100}
export SAVE_INTERVAL=${SAVE_INTERVAL:-100}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16}
export N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-4}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}

export ENABLE_EVAL=${ENABLE_EVAL:-1}
export EVAL_INTERVAL=${EVAL_INTERVAL:-100}
export SKIP_EVAL_BEFORE_TRAIN=${SKIP_EVAL_BEFORE_TRAIN:-1}
export EVAL_DATASET_NAME=${EVAL_DATASET_NAME:-symreg_dev}
export EVAL_DATA_PATH=${EVAL_DATA_PATH:-${ROOT_DIR}/26210880/0518_test_liubw/data/task/dev}
export N_SAMPLES_PER_EVAL_PROMPT=${N_SAMPLES_PER_EVAL_PROMPT:-1}
export EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0}
export EVAL_TOP_P=${EVAL_TOP_P:-1.0}
export EVAL_TOP_K=${EVAL_TOP_K:--1}
export EVAL_MAX_RESPONSE_LEN=${EVAL_MAX_RESPONSE_LEN:-16384}
export SYMREG_EVAL_PROMPT_FILE=${SYMREG_EVAL_PROMPT_FILE:-${ROOT_DIR}/26210880/0518_test_liubw/models/${MODEL_NAME}/prompt.txt}

export ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD:-1}
export SAVE_ROOT=${SAVE_ROOT:-${EXP_DIR}/outputs/rl_opd_eval100_v3_bsz64_${MODEL_NAME}}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-${SAVE_ROOT}/tensorboard}
export TB_PROJECT_NAME=${TB_PROJECT_NAME:-symreg-slime}
export TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-opd_eval100_v3_bsz64_${MODEL_NAME}}

if [ "${OPD_TYPE}" = "megatron" ] && [ ! -d "${OPD_TEACHER_LOAD}" ]; then
  echo "Missing OPD teacher checkpoint: ${OPD_TEACHER_LOAD}"
  echo "Run SFT first or set OPD_TEACHER_LOAD=/path/to/teacher_torch_dist."
  exit 1
fi

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
