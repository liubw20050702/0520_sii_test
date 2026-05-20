#!/usr/bin/env bash
# SFT for Qwen3-VL-8B-Thinking on the ind_v4 dataset (verl FSDP engine).
#
# Usage:
#   bash run_sft_qwen3vl_8b.sh                     # default 8 GPUs
#   NUM_TRAINERS=4 bash run_sft_qwen3vl_8b.sh      # override GPU count
#   SP_SIZE=2 NUM_TRAINERS=8 bash run_sft_qwen3vl_8b.sh
set -xeuo pipefail

WORKDIR=$(cd "$(dirname "$0")" && pwd)

MODEL_PATH=${MODEL_PATH:-/inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_test_liubw/models/Qwen3-VL-8B-Thinking}
TRAIN_FILES=${TRAIN_FILES:-${WORKDIR}/data/train.parquet}
VAL_FILES=${VAL_FILES:-${WORKDIR}/data/val.parquet}

NUM_TRAINERS=${NUM_TRAINERS:-8}
SP_SIZE=${SP_SIZE:-2}                # ulysses sequence parallel
FSDP_SIZE=${FSDP_SIZE:--1}
FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-1}
MAX_LENGTH=${MAX_LENGTH:-8192}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-16384}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
LR=${LR:-1e-5}

PROJECT_NAME=${PROJECT_NAME:-ind_v4_sft}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3vl-8b-thinking-fsdp${FSDP_STRATEGY}-sp${SP_SIZE}}
SAVE_DIR=${SAVE_DIR:-${WORKDIR}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}
LOGGER=${LOGGER:-"['console']"}      # set to "['console','wandb']" once wandb is logged in
RESUME_MODE=${RESUME_MODE:-auto}

mkdir -p "${SAVE_DIR}"

cd /inspire/qb-ilm2/project/26summer-camp-21/26210880/0519_verl/verl

torchrun --standalone --nnodes=1 --nproc-per-node="${NUM_TRAINERS}" \
    -m verl.trainer.sft_trainer \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.micro_batch_size_per_gpu="${MICRO_BATCH_SIZE_PER_GPU}" \
    data.max_length="${MAX_LENGTH}" \
    data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
    data.use_dynamic_bsz=True \
    data.pad_mode=no_padding \
    data.truncation=right \
    data.messages_key=messages \
    data.tools_key=tools \
    data.ignore_input_ids_mismatch=True \
    model.path="${MODEL_PATH}" \
    model.use_remove_padding=True \
    engine=fsdp \
    optim=fsdp \
    optim.lr="${LR}" \
    optim.lr_warmup_steps_ratio=0.03 \
    optim.weight_decay=0.1 \
    optim.betas="[0.9,0.95]" \
    optim.clip_grad=1.0 \
    optim.min_lr_ratio=0.1 \
    optim.warmup_style=cosine \
    engine.ulysses_sequence_parallel_size="${SP_SIZE}" \
    engine.strategy="${FSDP_STRATEGY}" \
    engine.fsdp_size="${FSDP_SIZE}" \
    trainer.default_local_dir="${SAVE_DIR}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.logger="${LOGGER}" \
    trainer.save_freq=500 \
    trainer.test_freq=200 \
    trainer.max_ckpt_to_keep=3 \
    trainer.resume_mode="${RESUME_MODE}" \
    checkpoint.save_contents=[model,optimizer,extra]
