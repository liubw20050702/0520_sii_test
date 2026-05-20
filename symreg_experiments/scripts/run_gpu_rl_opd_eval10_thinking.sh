#!/bin/bash
set -euo pipefail

# 30B Thinking -> 8B Thinking OPD smoke run.
# Runs 10 rollout steps and evaluates at step 10.
#
# This uses OPD_TYPE=sglang because the teacher is Qwen3-VL-30B-A3B and the
# student is Qwen3-VL-8B. Megatron OPD only supports same-architecture teachers.
# Start the teacher first with:
#   TEACHER_GPUS=2,3 TEACHER_TP=2 bash 26210880/symreg_experiments/scripts/start_sglang_teacher_qwen3vl30b_thinking_fp8.sh

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}

export MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
export MODEL_PATH=${MODEL_PATH:-${ROOT_DIR}/public/model/Qwen3-VL-8B-Thinking}
export INIT_LOAD=${INIT_LOAD:-${MODEL_PATH}}
export REF_LOAD=${REF_LOAD:-${MODEL_PATH}}
export ALGO=${ALGO:-grpo}
export ENABLE_OPD=1
export OPD_TYPE=${OPD_TYPE:-sglang}
export TEACHER_HOST=${TEACHER_HOST:-127.0.0.1}
export TEACHER_PORT=${TEACHER_PORT:-13141}
export OPD_RM_URL=${OPD_RM_URL:-http://${TEACHER_HOST}:${TEACHER_PORT}/generate}
export OPD_KL_COEF=${OPD_KL_COEF:-1.0}

export TRAIN_GPUS=${TRAIN_GPUS:-0,1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${TRAIN_GPUS}}
export NUM_GPUS=${NUM_GPUS:-2}
export ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-2}
export TP=${TP:-2}
export ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-2}

export DATA_DIR=${DATA_DIR:-${ROOT_DIR}/26210880/0518_dataBuilder_liubw/in_domain/output/ind_v3/sft_rl}

export NUM_ROLLOUT=${NUM_ROLLOUT:-10}
export SAVE_INTERVAL=${SAVE_INTERVAL:-10}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-4}
export N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-2}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
export ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-8192}
export ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-0.8}
export ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0}
export ROLLOUT_STOP_TOKEN_IDS=${ROLLOUT_STOP_TOKEN_IDS:-151658}
export SGLANG_SERVER_CONCURRENCY=${SGLANG_SERVER_CONCURRENCY:-8}

export ENABLE_EVAL=${ENABLE_EVAL:-1}
export EVAL_INTERVAL=${EVAL_INTERVAL:-10}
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
export KL_LOSS_COEF=${KL_LOSS_COEF:-0.0}
export KL_COEF=${KL_COEF:-0.0}

export SAVE_ROOT=${SAVE_ROOT:-${EXP_DIR}/outputs/rl_opd_eval10_30b_teacher_${MODEL_NAME}}
export ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD:-1}
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-${SAVE_ROOT}/tensorboard}
export TB_PROJECT_NAME=${TB_PROJECT_NAME:-symreg-slime}
export TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-opd_eval10_30b_teacher_${MODEL_NAME}}

if [ "${OPD_TYPE}" = "sglang" ] && ! curl -sf "http://${TEACHER_HOST}:${TEACHER_PORT}/health_generate" >/dev/null; then
  echo "Missing SGLang teacher server at http://${TEACHER_HOST}:${TEACHER_PORT}."
  echo "Start it with:"
  echo "  bash ${EXP_DIR}/scripts/start_sglang_teacher_qwen3vl30b_thinking_fp8.sh"
  exit 1
fi

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
