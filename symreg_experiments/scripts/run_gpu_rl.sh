#!/bin/bash
set -euo pipefail

# Online RL smoke/full training for Qwen3-VL-8B.
# Supported ALGO values: grpo, gspo, reinforce_plus_plus,
# reinforce_plus_plus_baseline, ppo.
#
# Optional recipes:
#   ENABLE_DAPO_FILTER=1      Add DAPO-style dynamic sampling.
#   ENABLE_DR_GRPO=1          Add Dr.GRPO-style pg_loss reducer.
#   ENABLE_OPD=1              Add OPD (on-policy distillation) using
#                             OPD_TYPE=sglang or OPD_TYPE=megatron.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}
# Old path kept for reference:
# SLIME_DIR=${ROOT_DIR}/public/slime
SLIME_DIR=${ROOT_DIR}/26210880/ours_public/slime
MEGATRON_LM_DIR=${MEGATRON_LM_DIR:-/root/Megatron-LM}

MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
MODEL_PATH=${MODEL_PATH:-${ROOT_DIR}/public/model/${MODEL_NAME}}
DATA_DIR=${DATA_DIR:-${EXP_DIR}/data/dev}
DATA_PATH=${DATA_PATH:-${DATA_DIR}/rl_train.jsonl}
EVAL_DATA_PATH=${EVAL_DATA_PATH:-${ROOT_DIR}/26210880/0518_test_liubw/data/task/dev}
ALGO=${ALGO:-grpo}
SAVE_ROOT=${SAVE_ROOT:-${EXP_DIR}/outputs/rl_${ALGO}_${MODEL_NAME}}
REF_LOAD=${REF_LOAD:-${MODEL_PATH}}
INIT_LOAD=${INIT_LOAD:-${MODEL_PATH}}
CRITIC_LOAD=${CRITIC_LOAD:-${INIT_LOAD}}
CRITIC_SAVE=${CRITIC_SAVE:-${SAVE_ROOT}_critic}
LOG_DIR=${LOG_DIR:-${SAVE_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/run_$(date -u +%Y%m%d_%H%M%S).log}

NUM_GPUS=${NUM_GPUS:-4}
ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-${NUM_GPUS}}
CRITIC_NUM_GPUS_PER_NODE=${CRITIC_NUM_GPUS_PER_NODE:-${ACTOR_NUM_GPUS_PER_NODE}}
TP=${TP:-4}
ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-${TP}}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-2}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-2}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-4}
NUM_ROLLOUT=${NUM_ROLLOUT:-1}
SAVE_INTERVAL=${SAVE_INTERVAL:-1}
ENABLE_EVAL=${ENABLE_EVAL:-1}
EVAL_INTERVAL=${EVAL_INTERVAL:-100}
SKIP_EVAL_BEFORE_TRAIN=${SKIP_EVAL_BEFORE_TRAIN:-1}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-4096}
ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-2048}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-0.8}
EVAL_MAX_RESPONSE_LEN=${EVAL_MAX_RESPONSE_LEN:-${ROLLOUT_MAX_RESPONSE_LEN}}
N_SAMPLES_PER_EVAL_PROMPT=${N_SAMPLES_PER_EVAL_PROMPT:-1}
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0}
EVAL_TOP_P=${EVAL_TOP_P:-1.0}
EVAL_TOP_K=${EVAL_TOP_K:--1}
ENABLE_DAPO_FILTER=${ENABLE_DAPO_FILTER:-0}
ENABLE_DR_GRPO=${ENABLE_DR_GRPO:-0}
ENABLE_OPD=${ENABLE_OPD:-0}
OPD_TYPE=${OPD_TYPE:-megatron}
OPD_TEACHER_LOAD=${OPD_TEACHER_LOAD:-${MODEL_PATH}}
OPD_KL_COEF=${OPD_KL_COEF:-1.0}
OPD_TEACHER_CKPT_STEP=${OPD_TEACHER_CKPT_STEP:-}
CUSTOM_REWARD_POST_PROCESS_PATH=${CUSTOM_REWARD_POST_PROCESS_PATH:-}
CUSTOM_RM_PATH=${CUSTOM_RM_PATH:-symreg.reward.symreg_rm}
SYMREG_EVAL_PROMPT_FILE=${SYMREG_EVAL_PROMPT_FILE:-}
ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD:-0}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${SAVE_ROOT}/tensorboard}
TB_PROJECT_NAME=${TB_PROJECT_NAME:-symreg-slime}
TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-${ALGO}_${MODEL_NAME}}

if [ ! -f "${DATA_PATH}" ]; then
  echo "Missing ${DATA_PATH}. Build it first:"
  echo "  bash ${EXP_DIR}/scripts/run_cpu_checks.sh"
  exit 1
fi
if [ "${ENABLE_EVAL}" = "1" ] && [ ! -e "${EVAL_DATA_PATH}" ]; then
  echo "Missing eval data path: ${EVAL_DATA_PATH}"
  echo "Set EVAL_DATA_PATH to a raw samples directory or a Slime-compatible jsonl/parquet file."
  exit 1
fi
if [ "${ENABLE_EVAL}" = "1" ] && [ -n "${SYMREG_EVAL_PROMPT_FILE}" ] && [ ! -f "${SYMREG_EVAL_PROMPT_FILE}" ]; then
  echo "Missing eval prompt file: ${SYMREG_EVAL_PROMPT_FILE}"
  exit 1
fi
if [ ! -d "${MODEL_PATH}" ]; then
  echo "Missing model path: ${MODEL_PATH}"
  exit 1
fi

case "${ALGO}" in
  grpo|gspo|reinforce_plus_plus|reinforce_plus_plus_baseline|ppo) ;;
  *)
    echo "Unsupported ALGO=${ALGO}"
    exit 1
    ;;
esac

if [ "${ENABLE_OPD}" = "1" ] && [ "${OPD_TYPE}" != "sglang" ] && [ "${OPD_TYPE}" != "megatron" ]; then
  echo "Unsupported OPD_TYPE=${OPD_TYPE}; expected sglang or megatron"
  exit 1
fi
if [ "${ENABLE_OPD}" = "1" ] && [ "${OPD_TYPE}" = "megatron" ] && [ ! -f "${OPD_TEACHER_LOAD}/latest_checkpointed_iteration.txt" ]; then
  echo "OPD_TYPE=megatron requires a torch_dist teacher checkpoint with latest_checkpointed_iteration.txt."
  echo "Got OPD_TEACHER_LOAD=${OPD_TEACHER_LOAD}"
  echo "Run SFT first or set OPD_TEACHER_LOAD to a converted/Slime checkpoint."
  exit 1
fi

if [ "${ALGO}" = "ppo" ] && [ "${NUM_GPUS}" -lt $((ACTOR_NUM_GPUS_PER_NODE + CRITIC_NUM_GPUS_PER_NODE)) ]; then
  echo "PPO needs separate actor and critic GPU bundles in Slime."
  echo "Got NUM_GPUS=${NUM_GPUS}, actor=${ACTOR_NUM_GPUS_PER_NODE}, critic=${CRITIC_NUM_GPUS_PER_NODE}."
  echo "For a 4-GPU smoke test use, for example: NUM_GPUS=4 ACTOR_NUM_GPUS_PER_NODE=2 CRITIC_NUM_GPUS_PER_NODE=2 TP=2."
  exit 1
fi

pkill -9 sglang 2>/dev/null || true
ray stop --force 2>/dev/null || true
pkill -9 ray 2>/dev/null || true
pkill -9 slime 2>/dev/null || true
pkill -9 redis 2>/dev/null || true

export PYTHONBUFFERED=16
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-${EXP_DIR}/.cache}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${EXP_DIR}/.cache/torch_extensions}
export FLASHINFER_CACHE_DIR=${FLASHINFER_CACHE_DIR:-${EXP_DIR}/.cache/flashinfer}
mkdir -p "${XDG_CACHE_HOME}" "${TORCH_EXTENSIONS_DIR}" "${FLASHINFER_CACHE_DIR}"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || true)
if [ "${NVLINK_COUNT:-0}" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi
echo "HAS_NVLINK=${HAS_NVLINK}"

cd "${SLIME_DIR}"
MODEL_ARGS_ROTARY_BASE=5000000 source "${SLIME_DIR}/scripts/models/qwen3-8B.sh"

CKPT_ARGS=(
  --hf-checkpoint "${MODEL_PATH}"
  --ref-load "${REF_LOAD}"
  --load "${INIT_LOAD}"
  --save "${SAVE_ROOT}"
  --save-interval "${SAVE_INTERVAL}"
  --no-save-optim
)

if [ -f "${INIT_LOAD}/latest_checkpointed_iteration.txt" ]; then
  CKPT_ARGS+=(--no-load-optim --no-load-rng --finetune)
fi

if [ "${ALGO}" = "ppo" ]; then
  CKPT_ARGS+=(--critic-load "${CRITIC_LOAD}" --critic-save "${CRITIC_SAVE}")
fi

ROLLOUT_ARGS=(
  --prompt-data "${DATA_PATH}"
  --input-key messages
  --tool-key tools
  --apply-chat-template
  --rollout-shuffle
  --custom-rm-path "${CUSTOM_RM_PATH}"
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
  --rollout-temperature "${ROLLOUT_TEMPERATURE}"
  --rollout-top-p "${ROLLOUT_TOP_P:-1.0}"
  --balance-data
  --loss-mask-type qwen3
)

if [ -n "${ROLLOUT_STOP:-}" ]; then
  # shellcheck disable=SC2206
  ROLLOUT_STOP_ARRAY=(${ROLLOUT_STOP})
  ROLLOUT_ARGS+=(--rollout-stop "${ROLLOUT_STOP_ARRAY[@]}")
fi

if [ -n "${ROLLOUT_STOP_TOKEN_IDS:-}" ]; then
  # shellcheck disable=SC2206
  ROLLOUT_STOP_TOKEN_IDS_ARRAY=(${ROLLOUT_STOP_TOKEN_IDS})
  ROLLOUT_ARGS+=(--rollout-stop-token-ids "${ROLLOUT_STOP_TOKEN_IDS_ARRAY[@]}")
fi

if [ "${ENABLE_DAPO_FILTER}" = "1" ]; then
  ROLLOUT_ARGS+=(
    --over-sampling-batch-size "${OVER_SAMPLING_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * 2))}"
    --dynamic-sampling-filter-path "${DYNAMIC_SAMPLING_FILTER_PATH:-symreg.filters.check_reward_nonzero_std_with_budget}"
  )
fi

if [ -n "${CUSTOM_REWARD_POST_PROCESS_PATH}" ]; then
  ROLLOUT_ARGS+=(--custom-reward-post-process-path "${CUSTOM_REWARD_POST_PROCESS_PATH}")
fi

EVAL_ARGS=()
if [ "${ENABLE_EVAL}" = "1" ]; then
  EVAL_ARGS=(
    --eval-function-path "${EVAL_FUNCTION_PATH:-symreg.eval_online.generate_rollout}"
    --custom-eval-rollout-log-function-path "${CUSTOM_EVAL_ROLLOUT_LOG_FUNCTION_PATH:-symreg.eval_online.log_eval_rollout_data}"
    --eval-interval "${EVAL_INTERVAL}"
    --eval-prompt-data "${EVAL_DATASET_NAME:-symreg_dev}" "${EVAL_DATA_PATH}"
    --n-samples-per-eval-prompt "${N_SAMPLES_PER_EVAL_PROMPT}"
    --eval-temperature "${EVAL_TEMPERATURE}"
    --eval-top-p "${EVAL_TOP_P}"
    --eval-top-k "${EVAL_TOP_K}"
    --eval-max-response-len "${EVAL_MAX_RESPONSE_LEN}"
  )
  if [ "${SKIP_EVAL_BEFORE_TRAIN}" = "1" ]; then
    EVAL_ARGS+=(--skip-eval-before-train)
  fi
fi

MULTIMODAL_KEYS='{"image":"images"}'

ALGO_ARGS=(
  --advantage-estimator "${ALGO}"
  --use-kl-loss
  --kl-loss-coef "${KL_LOSS_COEF:-0.0}"
  --kl-loss-type low_var_kl
  --kl-coef "${KL_COEF:-0.0}"
  --entropy-coef "${ENTROPY_COEF:-0.0}"
  --eps-clip "${EPS_CLIP:-0.2}"
)

if [ "${ALGO}" = "grpo" ] || [ "${ALGO}" = "gspo" ]; then
  ALGO_ARGS+=(--eps-clip-high "${EPS_CLIP_HIGH:-0.28}")
fi

if [ "${ALGO}" = "reinforce_plus_plus" ] || [ "${ALGO}" = "reinforce_plus_plus_baseline" ] || [ "${ALGO}" = "ppo" ]; then
  ALGO_ARGS+=(--normalize-advantages)
fi

if [ "${ALGO}" = "ppo" ]; then
  ALGO_ARGS=(
    --advantage-estimator "${ALGO}"
    --use-kl-loss
    --kl-loss-coef "${KL_LOSS_COEF:-0.0}"
    --kl-loss-type "${KL_LOSS_TYPE:-k1}"
    --kl-coef "${KL_COEF:-0.0}"
    --entropy-coef "${ENTROPY_COEF:-0.0}"
    --eps-clip "${EPS_CLIP:-4e-4}"
    --normalize-advantages
  )
  ALGO_ARGS+=(
    --num-critic-only-steps "${NUM_CRITIC_ONLY_STEPS:-1}"
    --critic-lr "${CRITIC_LR:-1e-5}"
    --value-clip "${VALUE_CLIP:-0.2}"
  )
fi

if [ "${ENABLE_DR_GRPO}" = "1" ]; then
  ALGO_ARGS+=(
    --disable-grpo-std-normalization
    --custom-pg-loss-reducer-function-path "${DR_GRPO_REDUCER_PATH:-symreg.dr_grpo.get_pg_loss_reducer}"
  )
fi

if [ "${ENABLE_OPD}" = "1" ]; then
  ALGO_ARGS+=(
    --use-opd
    --opd-type "${OPD_TYPE}"
    --opd-kl-coef "${OPD_KL_COEF}"
  )
  if [ "${OPD_TYPE}" = "megatron" ]; then
    ALGO_ARGS+=(--opd-teacher-load "${OPD_TEACHER_LOAD}")
    if [ -n "${OPD_TEACHER_CKPT_STEP}" ]; then
      ALGO_ARGS+=(--opd-teacher-ckpt-step "${OPD_TEACHER_CKPT_STEP}")
    fi
  else
    ROLLOUT_ARGS+=(
      --custom-rm-path slime.rollout.on_policy_distillation.reward_func
      --custom-reward-post-process-path slime.rollout.on_policy_distillation.post_process_rewards
      --rm-url "${OPD_RM_URL:?OPD_TYPE=sglang requires OPD_RM_URL, e.g. http://host:port/generate}"
    )
  fi
fi

if [ -n "${EXTRA_ALGO_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ALGO_ARGS_ARRAY=(${EXTRA_ALGO_ARGS})
  ALGO_ARGS+=("${EXTRA_ALGO_ARGS_ARRAY[@]}")
fi

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr "${LR:-1e-6}"
  --lr-decay-style "${LR_DECAY_STYLE:-constant}"
  --weight-decay "${WEIGHT_DECAY:-0.1}"
  --adam-beta1 0.9
  --adam-beta2 0.98
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.55}"
  --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY:-512}"
)

BACKEND_ARGS=(
  --train-backend megatron
  --tensor-model-parallel-size "${TP}"
  --sequence-parallel
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --megatron-to-hf-mode bridge
)

WANDB_ARGS=()
if [ -n "${WANDB_API_KEY:-}" ]; then
  WANDB_ARGS=(--use-wandb --wandb-project "${WANDB_PROJECT:-symreg-slime}" --wandb-group "rl-${ALGO}-${MODEL_NAME}" --wandb-key "${WANDB_API_KEY}" --disable-wandb-random-suffix)
fi

TENSORBOARD_ARGS=()
if [ "${ENABLE_TENSORBOARD}" = "1" ]; then
  mkdir -p "${TENSORBOARD_DIR}"
  TENSORBOARD_ARGS=(--use-tensorboard --tb-project-name "${TB_PROJECT_NAME}" --tb-experiment-name "${TB_EXPERIMENT_NAME}")
fi

mkdir -p "${LOG_DIR}"
echo "Logging to ${LOG_FILE}"
{
  echo "SLIME_DIR=${SLIME_DIR}"
  echo "SAVE_ROOT=${SAVE_ROOT}"
  echo "NUM_ROLLOUT=${NUM_ROLLOUT}"
  echo "ENABLE_EVAL=${ENABLE_EVAL}"
  echo "EVAL_INTERVAL=${EVAL_INTERVAL}"
  echo "EVAL_DATA_PATH=${EVAL_DATA_PATH}"
  echo "EVAL_MAX_RESPONSE_LEN=${EVAL_MAX_RESPONSE_LEN}"
  echo "SYMREG_EVAL_PROMPT_FILE=${SYMREG_EVAL_PROMPT_FILE}"
  echo "ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD}"
  echo "TENSORBOARD_DIR=${TENSORBOARD_DIR}"
  echo "INIT_LOAD=${INIT_LOAD}"
  echo "REF_LOAD=${REF_LOAD}"
  echo "CRITIC_LOAD=${CRITIC_LOAD}"
} | tee "${LOG_FILE}"

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" \
  --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265 2>&1 | tee -a "${LOG_FILE}"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_LM_DIR}:${SLIME_DIR}:${EXP_DIR}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"DAPO_MAX_DROPS_BEFORE_KEEP\": \"${DAPO_MAX_DROPS_BEFORE_KEEP:-8}\",
    \"DAPO_MIN_REWARD_STD\": \"${DAPO_MIN_REWARD_STD:-1e-6}\",
    \"DR_GRPO_DENOM\": \"${DR_GRPO_DENOM:-}\",
    \"SYMREG_EVAL_PROMPT_FILE\": \"${SYMREG_EVAL_PROMPT_FILE}\",
    \"TENSORBOARD_DIR\": \"${TENSORBOARD_DIR}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 train.py \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}" \
  --multimodal-keys "${MULTIMODAL_KEYS}" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  "${ALGO_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${WANDB_ARGS[@]}" \
  "${TENSORBOARD_ARGS[@]}" \
  "${BACKEND_ARGS[@]}" \
  ${COLOCATE_ARGS:---colocate} \
  ${CRITIC_RESOURCE_ARGS:-} 2>&1 | tee -a "${LOG_FILE}"
