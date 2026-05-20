#!/usr/bin/env bash
# Stage A: rollout N completions per prompt with vLLM, via verl's
# main_generation_server.
#
# Usage:
#   bash run_generate.sh                                  # full prompts.parquet
#   PROMPTS=/path/to/sub.parquet OUT=/tmp/gen.parquet \
#       N_SAMPLES=2 bash run_generate.sh                  # smoke
set -xeuo pipefail

WORKDIR=$(cd "$(dirname "$0")/.." && pwd)
VERL_ROOT=/inspire/qb-ilm2/project/26summer-camp-21/26210880/0519_verl/verl

MODEL_PATH=${MODEL_PATH:-/inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_test_liubw/models/Qwen3-VL-8B-Thinking}
PROMPTS=${PROMPTS:-${WORKDIR}/data/prompts.parquet}
OUT=${OUT:-${WORKDIR}/data/gen.parquet}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.85}

PROMPT_LENGTH=${PROMPT_LENGTH:-4096}
RESPONSE_LENGTH=${RESPONSE_LENGTH:-4096}
N_SAMPLES=${N_SAMPLES:-8}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.95}

mkdir -p "$(dirname "${OUT}")"

# Force ray.init() to start a fresh local cluster rather than auto-attach
# to whatever stale Ray instance the node may already be hosting (verl's
# main_generation_server calls ray.init() with no `address`, so it defers
# to env vars).
export RAY_ADDRESS=${RAY_ADDRESS:-local}

cd "${VERL_ROOT}"

python3 -m verl.trainer.main_generation_server \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    data.train_files="${PROMPTS}" \
    data.prompt_key=prompt \
    +data.output_path="${OUT}" \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature="${TEMPERATURE}" \
    actor_rollout_ref.rollout.top_p="${TOP_P}" \
    actor_rollout_ref.rollout.prompt_length="${PROMPT_LENGTH}" \
    actor_rollout_ref.rollout.response_length="${RESPONSE_LENGTH}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}" \
    actor_rollout_ref.rollout.n="${N_SAMPLES}" "$@"
