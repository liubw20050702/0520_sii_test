#!/bin/bash
set -euo pipefail

# SFT + local eval chain test for Qwen3-VL-8B.
# Runs SFT rollout steps without online SGLang eval, converts the final
# Megatron checkpoint to HuggingFace, then evaluates with 0518_test_liubw/eval.py.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}
# Old path kept for reference:
# SLIME_DIR=${ROOT_DIR}/public/slime
SLIME_DIR=${ROOT_DIR}/26210880/ours_public/slime
MEGATRON_LM_DIR=${MEGATRON_LM_DIR:-/root/Megatron-LM}

MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Instruct}
MODEL_PATH=${MODEL_PATH:-${ROOT_DIR}/public/model/${MODEL_NAME}}
INIT_LOAD=${INIT_LOAD:-${MODEL_PATH}}
DATA_DIR=${DATA_DIR:-${ROOT_DIR}/26210880/data_indomain_cot}
DATA_PATH=${DATA_PATH:-${DATA_DIR}/sft_train.jsonl}
EVAL_DATA_PATH=${EVAL_DATA_PATH:-${ROOT_DIR}/26210880/0518_test_liubw/data/task/dev}
SYMREG_EVAL_PROMPT_FILE=${SYMREG_EVAL_PROMPT_FILE:-${DATA_DIR}/prompt.txt}
EVAL_SCRIPT=${EVAL_SCRIPT:-${ROOT_DIR}/26210880/0518_test_liubw/eval.py}
EVAL_PYTHON=${EVAL_PYTHON:-${ROOT_DIR}/public/conda/eval/bin/python}

SAVE_ROOT=${SAVE_ROOT:-${EXP_DIR}/outputs/sft_eval300_cot_bsz64_${MODEL_NAME}}
LOG_DIR=${LOG_DIR:-${SAVE_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/run_$(date -u +%Y%m%d_%H%M%S).log}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${SAVE_ROOT}/tensorboard}
HF_EVAL_MODEL_DIR=${HF_EVAL_MODEL_DIR:-${SAVE_ROOT}/hf_eval_latest}

NUM_GPUS=${NUM_GPUS:-4}
TP=${TP:-4}
NUM_ROLLOUT=${NUM_ROLLOUT:-300}
SAVE_INTERVAL=${SAVE_INTERVAL:-300}
# For SFT, rollout_batch_size must be at least global_batch_size because one
# rollout produces the train samples consumed by that training round.
# Old small-batch defaults kept for reference:
# ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8}
# GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
# ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128}
# GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-64}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-4096}
LOCAL_EVAL_SPLIT=${LOCAL_EVAL_SPLIT:-dev}
LOCAL_EVAL_TP=${LOCAL_EVAL_TP:-4}
LOCAL_EVAL_DP=${LOCAL_EVAL_DP:-1}
LOCAL_EVAL_ENFORCE_EAGER=${LOCAL_EVAL_ENFORCE_EAGER:-1}
ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD:-1}
TB_PROJECT_NAME=${TB_PROJECT_NAME:-symreg-slime}
TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-sft_eval300_cot_bsz64_${MODEL_NAME}}

if [ ! -f "${DATA_PATH}" ]; then
  echo "Missing training data: ${DATA_PATH}"
  exit 1
fi
if [ ! -e "${EVAL_DATA_PATH}" ]; then
  echo "Missing eval data path: ${EVAL_DATA_PATH}"
  exit 1
fi
if [ ! -f "${SYMREG_EVAL_PROMPT_FILE}" ]; then
  echo "Missing eval prompt file: ${SYMREG_EVAL_PROMPT_FILE}"
  exit 1
fi
if [ ! -f "${EVAL_SCRIPT}" ]; then
  echo "Missing eval script: ${EVAL_SCRIPT}"
  exit 1
fi
if [ ! -x "${EVAL_PYTHON}" ]; then
  echo "Missing executable eval python: ${EVAL_PYTHON}"
  exit 1
fi
if [ ! -d "${MODEL_PATH}" ]; then
  echo "Missing model path: ${MODEL_PATH}"
  exit 1
fi
if [ ! -e "${INIT_LOAD}" ]; then
  echo "Missing init load path: ${INIT_LOAD}"
  exit 1
fi
if [ "${NUM_GPUS}" -ne 4 ] || [ "${TP}" -ne 4 ]; then
  echo "This script is intended for 4-card testing."
  echo "Got NUM_GPUS=${NUM_GPUS}, TP=${TP}."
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
mkdir -p "${LOG_DIR}" "${TENSORBOARD_DIR}" "${HF_EVAL_MODEL_DIR}"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || true)
if [ "${NVLINK_COUNT:-0}" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi
echo "HAS_NVLINK=${HAS_NVLINK}"

cd "${SLIME_DIR}"
MODEL_ARGS_ROTARY_BASE=5000000 source "${SLIME_DIR}/scripts/models/qwen3-8B.sh"

CKPT_ARGS=(
  --hf-checkpoint "${MODEL_PATH}"
  --load "${INIT_LOAD}"
  --save "${SAVE_ROOT}"
  --save-interval "${SAVE_INTERVAL}"
  --no-save-optim
)

if [ -f "${INIT_LOAD}/latest_checkpointed_iteration.txt" ]; then
  CKPT_ARGS+=(--no-load-optim --no-load-rng --finetune)
fi

SFT_ARGS=(
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data "${DATA_PATH}"
  --input-key messages
  --tool-key tools
  --rollout-shuffle
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --loss-type sft_loss
  --loss-mask-type qwen3
  --calculate-per-token-loss
  --disable-compute-advantages-and-returns
  # train_sft_late_eval sets debug_train_only internally for SFT rollout.
  # Passing it here would trigger that driver's guard.
  # --debug-train-only
)

# Old online eval args kept for reference. They are intentionally not passed;
# local eval below uses 0518_test_liubw/eval.py exactly.
# EVAL_ARGS=(
#   --eval-function-path symreg.eval_online.generate_rollout
#   --custom-eval-rollout-log-function-path symreg.eval_online.log_eval_rollout_data
#   --eval-interval "${EVAL_INTERVAL}"
#   --eval-prompt-data "${EVAL_DATASET_NAME}" "${EVAL_DATA_PATH}"
#   --n-samples-per-eval-prompt "${N_SAMPLES_PER_EVAL_PROMPT}"
#   --eval-temperature "${EVAL_TEMPERATURE}"
#   --eval-top-p "${EVAL_TOP_P}"
#   --eval-top-k "${EVAL_TOP_K}"
#   --eval-max-response-len "${EVAL_MAX_RESPONSE_LEN}"
# )

MULTIMODAL_KEYS='{"image":"images"}'

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr "${LR:-1e-5}"
  --lr-decay-style cosine
  --min-lr "${MIN_LR:-1e-6}"
  --lr-warmup-fraction "${LR_WARMUP_FRACTION:-0.1}"
  --weight-decay "${WEIGHT_DECAY:-0.1}"
  --adam-beta1 0.9
  --adam-beta2 0.95
)

# Old SGLang eval args kept for reference. Pure SFT uses --debug-train-only.
# SGLANG_ARGS=(
#   --num-gpus-per-node "${NUM_GPUS}"
#   --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
#   --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
#   --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY}"
# )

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
  WANDB_ARGS=(--use-wandb --wandb-project "${WANDB_PROJECT:-symreg-slime}" --wandb-group "sft-eval300-cot-${MODEL_NAME}" --wandb-key "${WANDB_API_KEY}" --disable-wandb-random-suffix)
fi

TENSORBOARD_ARGS=()
if [ "${ENABLE_TENSORBOARD}" = "1" ]; then
  TENSORBOARD_ARGS=(--use-tensorboard --tb-project-name "${TB_PROJECT_NAME}" --tb-experiment-name "${TB_EXPERIMENT_NAME}")
fi

echo "Logging to ${LOG_FILE}"
{
  echo "SLIME_DIR=${SLIME_DIR}"
  echo "MODEL_PATH=${MODEL_PATH}"
  echo "INIT_LOAD=${INIT_LOAD}"
  echo "DATA_PATH=${DATA_PATH}"
  echo "SAVE_ROOT=${SAVE_ROOT}"
  echo "NUM_ROLLOUT=${NUM_ROLLOUT}"
  echo "EVAL_DATA_PATH=${EVAL_DATA_PATH}"
  echo "SYMREG_EVAL_PROMPT_FILE=${SYMREG_EVAL_PROMPT_FILE}"
  echo "EVAL_SCRIPT=${EVAL_SCRIPT}"
  echo "EVAL_PYTHON=${EVAL_PYTHON}"
  echo "HF_EVAL_MODEL_DIR=${HF_EVAL_MODEL_DIR}"
  echo "LOCAL_EVAL_SPLIT=${LOCAL_EVAL_SPLIT}"
  echo "LOCAL_EVAL_TP=${LOCAL_EVAL_TP}"
  echo "LOCAL_EVAL_DP=${LOCAL_EVAL_DP}"
  echo "ENABLE_TENSORBOARD=${ENABLE_TENSORBOARD}"
  echo "TENSORBOARD_DIR=${TENSORBOARD_DIR}"
} | tee "${LOG_FILE}"

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" \
  --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265 2>&1 | tee -a "${LOG_FILE}"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_LM_DIR}:${SLIME_DIR}:${EXP_DIR}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"TENSORBOARD_DIR\": \"${TENSORBOARD_DIR}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 -m symreg.train_sft_late_eval \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node "${NUM_GPUS}" \
  --multimodal-keys "${MULTIMODAL_KEYS}" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${SFT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${WANDB_ARGS[@]}" \
  "${TENSORBOARD_ARGS[@]}" \
  "${BACKEND_ARGS[@]}" \
  --colocate 2>&1 | tee -a "${LOG_FILE}"

ray stop --force 2>&1 | tee -a "${LOG_FILE}"
pkill -9 ray 2>/dev/null || true
pkill -9 redis 2>/dev/null || true

echo "Converting latest Megatron checkpoint to HF: ${HF_EVAL_MODEL_DIR}" | tee -a "${LOG_FILE}"
rm -rf "${HF_EVAL_MODEL_DIR}"
INPUT_DIR="${SAVE_ROOT}" \
OUTPUT_DIR="${HF_EVAL_MODEL_DIR}" \
ORIGIN_HF_DIR="${MODEL_PATH}" \
MODEL_NAME="${MODEL_NAME}" \
bash "${EXP_DIR}/scripts/convert_latest_to_hf.sh" 2>&1 | tee -a "${LOG_FILE}"

cp "${SYMREG_EVAL_PROMPT_FILE}" "${HF_EVAL_MODEL_DIR}/prompt.txt"

LOCAL_EVAL_ARGS=(
  "${EVAL_SCRIPT}"
  "--model_path" "${HF_EVAL_MODEL_DIR}"
  "--split" "${LOCAL_EVAL_SPLIT}"
  "--tp" "${LOCAL_EVAL_TP}"
  "--dp" "${LOCAL_EVAL_DP}"
)

if [ "${LOCAL_EVAL_ENFORCE_EAGER}" = "1" ]; then
  LOCAL_EVAL_ARGS+=(--enforce-eager)
fi

echo "Running local eval.py on ${HF_EVAL_MODEL_DIR}" | tee -a "${LOG_FILE}"
"${EVAL_PYTHON}" "${LOCAL_EVAL_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"

# Old generic online-eval mode kept for reference. It starts SGLang before
# training and calls update_weights every step, which is very slow for SFT.
# ray job submit --address="http://127.0.0.1:8265" \
#   --runtime-env-json="${RUNTIME_ENV_JSON}" \
#   -- python3 train.py \
#   --actor-num-nodes 1 \
#   --actor-num-gpus-per-node "${NUM_GPUS}" \
#   --multimodal-keys "${MULTIMODAL_KEYS}" \
#   "${MODEL_ARGS[@]}" \
#   "${CKPT_ARGS[@]}" \
#   "${SFT_ARGS[@]}" \
#   "${EVAL_ARGS[@]}" \
#   "${OPTIMIZER_ARGS[@]}" \
#   "${SGLANG_ARGS[@]}" \
#   "${WANDB_ARGS[@]}" \
#   "${TENSORBOARD_ARGS[@]}" \
#   "${BACKEND_ARGS[@]}" \
#   --colocate 2>&1 | tee -a "${LOG_FILE}"
