#!/bin/bash
# =============================================================================
# Slime SFT training script for Qwen3-VL-8B-Thinking
# Task: symbolic regression (function curve → numpy expression)
#
# Usage:
#   # Default: 8 GPUs, colocate mode
#   bash training.sh
#
#   # Custom GPU count
#   SLIME_SCRIPT_NUM_GPUS=4 bash training.sh
#
#   # Use external Ray cluster
#   SLIME_SCRIPT_EXTERNAL_RAY=1 bash training.sh
#
# Prerequisites:
#   - Docker: slimerl/slime:latest
#   - Model: Qwen/Qwen3-VL-8B-Thinking downloaded to /root/models/
#   - Data:  sft_train.jsonl in the same directory as this script
# =============================================================================

set -e


# --------------- Configuration ---------------
TRAIN_BACKEND="megatron"
MODEL_NAME="Qwen3-VL-8B-Instruct"
NUM_GPUS=${SLIME_SCRIPT_NUM_GPUS:-4}

# Model and data paths (adjust these to your environment)
MODEL_PATH="/add/path/here"
DATA_PATH="/add/path/here"
SAVE_PATH="/inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_test_liubw"

if [ ! -f "$DATA_PATH" ]; then
    echo "Error: Training data not found at ${DATA_PATH}"
    echo "Please run build_sft_data.py first to generate sft_train.jsonl"
    exit 1
fi

MODEL_NAME_LOWER=$(echo "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')

# External Ray flag
if [ -z "$SLIME_SCRIPT_EXTERNAL_RAY" ] || [ "$SLIME_SCRIPT_EXTERNAL_RAY" = "0" ]; then
    USE_EXTERNAL_RAY=0
else
    USE_EXTERNAL_RAY=1
fi

# --------------- Cleanup ---------------
pkill -9 sglang 2>/dev/null || true
sleep 2
if [ "$USE_EXTERNAL_RAY" = "0" ]; then
    ray stop --force 2>/dev/null || true
    pkill -9 ray 2>/dev/null || true
fi
pkill -9 slime 2>/dev/null || true
sleep 2
if [ "$USE_EXTERNAL_RAY" = "0" ]; then
    pkill -9 ray 2>/dev/null || true
fi
pkill -9 slime 2>/dev/null || true
pkill -9 redis 2>/dev/null || true

set -ex

export PYTHONBUFFERED=16

# Detect NVLink
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# --------------- Download model if not present ---------------
if [ ! -d "$MODEL_PATH" ]; then
    echo "Downloading ${MODEL_NAME}..."
    mkdir -p "$(dirname "$MODEL_PATH")"
    hf download Qwen/${MODEL_NAME} --local-dir ${MODEL_PATH}
fi

# --------------- Model args (Qwen3-8B architecture) ---------------
# Load from slime's model config, with VL rotary-base override
SLIME_DIR=${SLIME_SCRIPT_SLIME_DIR:-"/root/slime"}
MEGATRON_LM_DIR=${SLIME_SCRIPT_MEGATRON_LM_DIR:-"/root/Megatron-LM"}
MODEL_ARGS_ROTARY_BASE=5000000 source "${SLIME_DIR}/scripts/models/qwen3-8B.sh"

# --------------- Checkpoint args ---------------
CKPT_ARGS=(
    --hf-checkpoint ${MODEL_PATH}
    --load ${MODEL_PATH}
    --save ${SAVE_PATH}
    --save-interval 50
)

# --------------- SFT args ---------------
SFT_ARGS=(
    --rollout-function-path slime.rollout.sft_rollout.generate_rollout
    --prompt-data ${DATA_PATH}
    --input-key messages
    --tool-key tools
    --rollout-shuffle
    --num-epoch 5
    --rollout-batch-size 64
    --global-batch-size 64

    --loss-type sft_loss
    --loss-mask-type qwen3
    --calculate-per-token-loss
    --disable-compute-advantages-and-returns
    --debug-train-only
)

# --------------- Multimodal keys (for VLM image data) ---------------
MULTIMODAL_KEYS='{"image": "images"}'

# --------------- Optimizer args ---------------
OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --lr-decay-style cosine
    --min-lr 1e-6
    --lr-warmup-fraction 0.1
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
)

# --------------- Wandb args (optional) ---------------
if [ -n "$WANDB_API_KEY" ]; then
    WANDB_ARGS=(
        --use-wandb
        --wandb-project slime-symreg-sft
        --wandb-group ${MODEL_NAME_LOWER}-${TRAIN_BACKEND}
        --wandb-key ${WANDB_API_KEY}
        --disable-wandb-random-suffix
    )
else
    WANDB_ARGS=()
fi

# --------------- Backend args (Megatron) ---------------
BACKEND_ARGS=(
    --train-backend megatron
    --tensor-model-parallel-size 4
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 32768
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
    --megatron-to-hf-mode bridge
)

# --------------- Start Ray ---------------
if [ "$USE_EXTERNAL_RAY" = "0" ]; then
    export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
    export no_proxy="127.0.0.1,${MASTER_ADDR}"
    ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} \
        --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
fi

# --------------- Build runtime env ---------------
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_LM_DIR}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

# cd /path/to/your/slime
# --------------- Submit training job ---------------
ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 train_async.py \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node ${NUM_GPUS} \
    --multimodal-keys "${MULTIMODAL_KEYS}" \
    ${MODEL_ARGS[@]} \
    ${CKPT_ARGS[@]} \
    ${SFT_ARGS[@]} \
    ${OPTIMIZER_ARGS[@]} \
    ${WANDB_ARGS[@]} \
    ${BACKEND_ARGS[@]}

