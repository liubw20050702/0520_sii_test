#!/bin/bash
set -euo pipefail

# DAPO-style smoke test for symreg.
# Keeps the GRPO mixed reward, enables non-zero-std dynamic sampling, uses
# a shorter rollout budget, and evaluates every 20 steps.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}

export MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
export ALGO=${ALGO:-grpo}
GRPO_INIT_CKPT=${GRPO_INIT_CKPT:-${EXP_DIR}/outputs/rl_grpo_eval20_mix_Qwen3-VL-8B-Thinking}
export INIT_LOAD=${INIT_LOAD:-${GRPO_INIT_CKPT}}
export REF_LOAD=${REF_LOAD:-${ROOT_DIR}/public/model/${MODEL_NAME}}
export ENABLE_DAPO_FILTER=1
export DAPO_MAX_DROPS_BEFORE_KEEP=${DAPO_MAX_DROPS_BEFORE_KEEP:-2}
export DAPO_MIN_REWARD_STD=${DAPO_MIN_REWARD_STD:-1e-6}
export OVER_SAMPLING_BATCH_SIZE=${OVER_SAMPLING_BATCH_SIZE:-8}

export NUM_GPUS=${NUM_GPUS:-4}
export ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-4}
export TP=${TP:-4}
export ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-4}

export NUM_ROLLOUT=${NUM_ROLLOUT:-20}
export SAVE_INTERVAL=${SAVE_INTERVAL:-20}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8}
export N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
export ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-4096}
export ROLLOUT_STOP_TOKEN_IDS=${ROLLOUT_STOP_TOKEN_IDS:-151658}
export DATA_DIR=${DATA_DIR:-${ROOT_DIR}/26210880/0518_dataBuilder_liubw/in_domain/output/ind_v3/sft_rl}

export ENABLE_EVAL=${ENABLE_EVAL:-1}
export EVAL_INTERVAL=${EVAL_INTERVAL:-20}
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

export SAVE_ROOT=${SAVE_ROOT:-${EXP_DIR}/outputs/rl_dapo_from_grpo20_eval20_mix_${MODEL_NAME}}
export ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD:-1}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-${SAVE_ROOT}/tensorboard}
export TB_PROJECT_NAME=${TB_PROJECT_NAME:-symreg-slime}
export TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-dapo_eval20_mix_${MODEL_NAME}}

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
