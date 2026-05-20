#!/bin/bash
set -euo pipefail

# PPO needs an extra critic placement group. Defaults assume 4 visible GPUs:
# 2 for actor/rollout TP, 2 for critic. Override env vars for other layouts.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-8B-Thinking}
EXP_DIR=${EXP_DIR:-${ROOT_DIR}/26210880/symreg_experiments}
SFT_CKPT=${SFT_CKPT:-${EXP_DIR}/outputs/sft_${MODEL_NAME}}
PPO_INIT_CKPT=${PPO_INIT_CKPT:-${SFT_CKPT}}
export ALGO=${ALGO:-ppo}
export NUM_GPUS=${NUM_GPUS:-4}
export ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-2}
export CRITIC_NUM_GPUS_PER_NODE=${CRITIC_NUM_GPUS_PER_NODE:-2}
export TP=${TP:-2}
export ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-2}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-4}
export NUM_CRITIC_ONLY_STEPS=${NUM_CRITIC_ONLY_STEPS:-1}
export CRITIC_LR=${CRITIC_LR:-1e-5}
export SAVE_ROOT=${SAVE_ROOT:-${ROOT_DIR}/26210880/symreg_experiments/outputs/rl_ppo_${MODEL_NAME}}
export REF_LOAD=${REF_LOAD:-${PPO_INIT_CKPT}}
export INIT_LOAD=${INIT_LOAD:-${PPO_INIT_CKPT}}
export CRITIC_LOAD=${CRITIC_LOAD:-${PPO_INIT_CKPT}}
export CRITIC_RESOURCE_ARGS=${CRITIC_RESOURCE_ARGS:-"--critic-num-nodes 1 --critic-num-gpus-per-node ${CRITIC_NUM_GPUS_PER_NODE}"}

for ckpt_var in REF_LOAD INIT_LOAD CRITIC_LOAD; do
  ckpt_path=${!ckpt_var}
  if [ ! -f "${ckpt_path}/latest_checkpointed_iteration.txt" ]; then
    echo "PPO requires ${ckpt_var} to be a torch_dist checkpoint with latest_checkpointed_iteration.txt."
    echo "Got ${ckpt_var}=${ckpt_path}"
    echo "Run SFT first or set PPO_INIT_CKPT=/path/to/*_torch_dist."
    exit 1
  fi
done

exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl.sh"
