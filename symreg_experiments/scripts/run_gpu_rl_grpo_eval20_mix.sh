#!/bin/bash
set -euo pipefail

# GRPO v5 resume run.
# Continues from the 2-step v5 smoke checkpoint, saves every step, and evaluates at step 100.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
export MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}

export ALGO=${ALGO:-grpo}
export NUM_GPUS=${NUM_GPUS:-4}
export ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-4}
export TP=${TP:-4}
export ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-4}

export RESUME_FROM=${RESUME_FROM:-${ROOT_DIR}/26210880/symreg_experiments/outputs/rl_grpo_eval2_v5_from_scratch_${MODEL_NAME}}
export INIT_LOAD=${INIT_LOAD:-${RESUME_FROM}}
export REF_LOAD=${REF_LOAD:-${ROOT_DIR}/public/model/${MODEL_NAME}}

export NUM_ROLLOUT=${NUM_ROLLOUT:-100}
export SAVE_INTERVAL=${SAVE_INTERVAL:-1}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-4}
export N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-4}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16}
export ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-16384}
export ROLLOUT_STOP_TOKEN_IDS=${ROLLOUT_STOP_TOKEN_IDS:-151658}
export SGLANG_SERVER_CONCURRENCY=${SGLANG_SERVER_CONCURRENCY:-16}
export DATA_DIR=${DATA_DIR:-${ROOT_DIR}/26210880/0518_dataBuilder_liubw/in_domain/output/ind_v5/sft_rl}
export DATA_PATH=${DATA_PATH:-${DATA_DIR}/rl_train_slime.jsonl}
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
export SYMREG_EVAL_PROMPT_FILE=${SYMREG_EVAL_PROMPT_FILE:-${ROOT_DIR}/26210880/0518_test_liubw/models/${MODEL_NAME}/prompt_v5_minimal.txt}
export CUSTOM_RM_PATH=${CUSTOM_RM_PATH:-symreg.reward.symreg_strict_format_shaped_rm}
export KL_LOSS_COEF=${KL_LOSS_COEF:-0.001}
export KL_COEF=${KL_COEF:-0.0}

export SAVE_ROOT=${SAVE_ROOT:-${ROOT_DIR}/26210880/symreg_experiments/outputs/rl_grpo_resume100_v5_from_iter1_${MODEL_NAME}}
export ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD:-1}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-${SAVE_ROOT}/tensorboard}
export TB_PROJECT_NAME=${TB_PROJECT_NAME:-symreg-slime}
export TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-grpo_resume100_v5_from_iter1_${MODEL_NAME}}

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"


INPUT_ROOT=/inspire/qb-ilm2/project/26summer-camp-21/26210880/symreg_experiments/outputs/rl_grpo_resume100_v5_from_iter1_Qwen3-VL-8B-Thinking bash /inspire/qb-ilm2/project/26summer-camp-21/26210880/symreg_experiments/scripts/convert_all_iters_to_hf.sh