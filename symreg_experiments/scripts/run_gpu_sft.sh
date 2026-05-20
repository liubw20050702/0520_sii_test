#!/bin/bash
set -euo pipefail

# SFT smoke/full training for Qwen3-VL-8B on the symbolic-regression data.
# Run from any directory. Override paths via environment variables.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}
# Old path kept for reference:
# SLIME_DIR=${ROOT_DIR}/public/slime
SLIME_DIR=${ROOT_DIR}/26210880/ours_public/slime
MEGATRON_LM_DIR=${MEGATRON_LM_DIR:-/root/Megatron-LM}

MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
MODEL_PATH=${MODEL_PATH:-${ROOT_DIR}/public/model/${MODEL_NAME}}
DATA_DIR=${DATA_DIR:-${EXP_DIR}/data/dev}
DATA_PATH=${DATA_PATH:-${DATA_DIR}/sft_train.jsonl}
SAVE_ROOT=${SAVE_ROOT:-${EXP_DIR}/outputs/sft_${MODEL_NAME}}

NUM_GPUS=${NUM_GPUS:-4}
TP=${TP:-4}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
NUM_EPOCH=${NUM_EPOCH:-1}
SAVE_INTERVAL=${SAVE_INTERVAL:-10}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-4096}

if [ ! -f "${DATA_PATH}" ]; then
  echo "Missing ${DATA_PATH}. Build it first:"
  echo "  bash ${EXP_DIR}/scripts/run_cpu_checks.sh"
  exit 1
fi
if [ ! -d "${MODEL_PATH}" ]; then
  echo "Missing model path: ${MODEL_PATH}"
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
  --load "${MODEL_PATH}"
  --save "${SAVE_ROOT}"
  --save-interval "${SAVE_INTERVAL}"
  --no-save-optim
)

SFT_ARGS=(
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data "${DATA_PATH}"
  --input-key messages
  --tool-key tools
  --rollout-shuffle
  --num-epoch "${NUM_EPOCH}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --loss-type sft_loss
  --loss-mask-type qwen3
  --calculate-per-token-loss
  --disable-compute-advantages-and-returns
  --debug-train-only
)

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
  WANDB_ARGS=(--use-wandb --wandb-project "${WANDB_PROJECT:-symreg-slime}" --wandb-group "sft-${MODEL_NAME}" --wandb-key "${WANDB_API_KEY}" --disable-wandb-random-suffix)
fi

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" \
  --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_LM_DIR}:${SLIME_DIR}:${EXP_DIR}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 train_async.py \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node "${NUM_GPUS}" \
  --multimodal-keys "${MULTIMODAL_KEYS}" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${SFT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${WANDB_ARGS[@]}" \
  "${BACKEND_ARGS[@]}"
