#!/bin/bash
set -euo pipefail

# OPD smoke test on top of GRPO mixed reward.
# Runs 5 rollout steps, evaluates every 5 steps, and keeps the current
# GRPO-style mixed reward while enabling Megatron OPD.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}

export MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
export ALGO=${ALGO:-grpo}
export ENABLE_OPD=1
export OPD_TYPE=${OPD_TYPE:-megatron}
export OPD_TEACHER_LOAD=${OPD_TEACHER_LOAD:-${EXP_DIR}/outputs/sft_eval100_cot_bsz64_Qwen3-VL-8B-Thinking}
export OPD_KL_COEF=${OPD_KL_COEF:-1.0}

export NUM_GPUS=${NUM_GPUS:-4}
export ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-4}
export TP=${TP:-4}
export ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-4}

export NUM_ROLLOUT=${NUM_ROLLOUT:-5}
export SAVE_INTERVAL=${SAVE_INTERVAL:-5}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16}
export N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-4}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
export ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-8192}
export DATA_DIR=${DATA_DIR:-${ROOT_DIR}/26210880/0518_dataBuilder_liubw/in_domain/output/ind_v3/sft_rl}

export ENABLE_EVAL=${ENABLE_EVAL:-1}
export EVAL_INTERVAL=${EVAL_INTERVAL:-5}
export SKIP_EVAL_BEFORE_TRAIN=${SKIP_EVAL_BEFORE_TRAIN:-1}
export EVAL_DATASET_NAME=${EVAL_DATASET_NAME:-symreg_dev}
export EVAL_DATA_PATH=${EVAL_DATA_PATH:-${ROOT_DIR}/26210880/0518_test_liubw/data/task/dev}
export N_SAMPLES_PER_EVAL_PROMPT=${N_SAMPLES_PER_EVAL_PROMPT:-1}
export EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0}
export EVAL_TOP_P=${EVAL_TOP_P:-1.0}
export EVAL_TOP_K=${EVAL_TOP_K:--1}
export EVAL_MAX_RESPONSE_LEN=${EVAL_MAX_RESPONSE_LEN:-16384}
export SYMREG_EVAL_PROMPT_FILE=${SYMREG_EVAL_PROMPT_FILE:-${ROOT_DIR}/26210880/0518_test_liubw/models/${MODEL_NAME}/prompt.txt}

export CUSTOM_RM_PATH=${CUSTOM_RM_PATH:-symreg.reward.symreg_format_acc_rm}
export KL_LOSS_COEF=${KL_LOSS_COEF:-0.01}
export KL_COEF=${KL_COEF:-0.0}

export SAVE_ROOT=${SAVE_ROOT:-${EXP_DIR}/outputs/rl_opd_eval5_mix_${MODEL_NAME}}
export ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD:-1}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-${SAVE_ROOT}/tensorboard}
export TB_PROJECT_NAME=${TB_PROJECT_NAME:-symreg-slime}
export TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-opd_eval5_mix_${MODEL_NAME}}

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
