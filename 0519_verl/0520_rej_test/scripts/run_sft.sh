#!/usr/bin/env bash
# Stage D wrapper: re-use 0519_sft_test/run_sft_qwen3vl_8b.sh against the
# RAFT-mined parquet, without modifying the original script.
set -xeuo pipefail

WORKDIR=$(cd "$(dirname "$0")/.." && pwd)

TRAIN_FILES=${TRAIN_FILES:-${WORKDIR}/data/raft_train.parquet}
VAL_FILES=${VAL_FILES:-${WORKDIR}/data/raft_val.parquet}

PROJECT_NAME=${PROJECT_NAME:-ind_v4_raft}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3vl-8b-thinking-raft}
SAVE_DIR=${SAVE_DIR:-${WORKDIR}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}

TRAIN_FILES="${TRAIN_FILES}" \
VAL_FILES="${VAL_FILES}" \
PROJECT_NAME="${PROJECT_NAME}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
SAVE_DIR="${SAVE_DIR}" \
bash /inspire/qb-ilm2/project/26summer-camp-21/26210880/0519_verl/0519_sft_test/run_sft_qwen3vl_8b.sh "$@"
