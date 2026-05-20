# Symbolic Regression Slime Experiments

This directory is separate from `public/`. It contains local scripts for CPU data checks and GPU training smoke tests.

## CPU Checks

Run on the current CPU machine:

```bash
cd /inspire/qb-ilm2/project/26summer-camp-21
bash 26210880/symreg_experiments/scripts/run_cpu_checks.sh
```

Outputs:

- `26210880/symreg_experiments/data/dev/sft_train.jsonl`
- `26210880/symreg_experiments/data/dev/rl_train.jsonl`
- `26210880/symreg_experiments/data/dev/prompt_preview.txt`

SFT data has user + assistant tool call. RL data has only user prompt; reward is computed online from model outputs.

## GPU SFT Smoke Test

Copy the whole repo/work directory to the GPU machine with the same paths, or override `ROOT_DIR`, `SLIME_DIR`, `MODEL_PATH`, and `MEGATRON_LM_DIR`.

Small smoke test:

```bash
cd /inspire/qb-ilm2/project/26summer-camp-21
NUM_GPUS=4 TP=4 NUM_EPOCH=1 ROLLOUT_BATCH_SIZE=8 GLOBAL_BATCH_SIZE=8 \
bash 26210880/symreg_experiments/scripts/run_gpu_sft.sh
```

Larger SFT run:

```bash
NUM_GPUS=4 TP=4 NUM_EPOCH=3 ROLLOUT_BATCH_SIZE=32 GLOBAL_BATCH_SIZE=32 \
SAVE_ROOT=/path/to/save/symreg_sft \
bash 26210880/symreg_experiments/scripts/run_gpu_sft.sh
```

## GPU RL Smoke Tests

The RL script uses `symreg.reward.symreg_rm` as `--custom-rm-path`. It extracts `submit_expression`, evaluates the expression on `metadata.test_points`, and returns reward `1.0` when `R2 >= 0.99`.

RL uses `--apply-chat-template`. This is required by Slime's default `sglang_rollout`: the rollout processor expects `sample.prompt` to be a rendered string, not a list of OpenAI message dicts.

Important batch relation:

```text
GLOBAL_BATCH_SIZE = ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT / NUM_STEPS_PER_ROLLOUT
```

The scripts leave `NUM_STEPS_PER_ROLLOUT` unset, so use:

```text
GLOBAL_BATCH_SIZE = ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT
```

GRPO:

```bash
ALGO=grpo NUM_GPUS=4 TP=4 ROLLOUT_BATCH_SIZE=2 N_SAMPLES_PER_PROMPT=2 GLOBAL_BATCH_SIZE=4 NUM_ROLLOUT=1 \
bash 26210880/symreg_experiments/scripts/run_gpu_rl.sh
```

GSPO:

```bash
ALGO=gspo NUM_GPUS=4 TP=4 ROLLOUT_BATCH_SIZE=2 N_SAMPLES_PER_PROMPT=2 GLOBAL_BATCH_SIZE=4 NUM_ROLLOUT=1 \
bash 26210880/symreg_experiments/scripts/run_gpu_rl.sh
```

REINFORCE++:

```bash
ALGO=reinforce_plus_plus NUM_GPUS=4 TP=4 ROLLOUT_BATCH_SIZE=2 N_SAMPLES_PER_PROMPT=2 GLOBAL_BATCH_SIZE=4 NUM_ROLLOUT=1 \
bash 26210880/symreg_experiments/scripts/run_gpu_rl.sh
```

REINFORCE++ baseline:

```bash
ALGO=reinforce_plus_plus_baseline NUM_GPUS=4 TP=4 ROLLOUT_BATCH_SIZE=2 N_SAMPLES_PER_PROMPT=2 GLOBAL_BATCH_SIZE=4 NUM_ROLLOUT=1 \
bash 26210880/symreg_experiments/scripts/run_gpu_rl.sh
```

PPO:

```bash
ALGO=ppo NUM_GPUS=4 TP=4 ROLLOUT_BATCH_SIZE=2 N_SAMPLES_PER_PROMPT=2 GLOBAL_BATCH_SIZE=4 NUM_ROLLOUT=1 \
bash 26210880/symreg_experiments/scripts/run_gpu_rl.sh
```

PPO allocates a critic model in Slime. If 4 GPUs are insufficient, use more GPUs or reduce memory pressure. For first validation, prioritize SFT and GRPO.

## Convert Latest Megatron Checkpoint to HF

```bash
INPUT_DIR=/path/to/save/root \
OUTPUT_DIR=/path/to/output_hf \
bash 26210880/symreg_experiments/scripts/convert_latest_to_hf.sh
```

The resulting HF directory is the model path you pass to `eval.py`.

## Official Dev Eval

Do not modify `public/eval.py`. Prefer running a copied evaluation workspace, because the provided script writes under its own directory.

Example after conversion:

```bash
cd /inspire/qb-ilm2/project/26summer-camp-21
bash 26210880/symreg_experiments/scripts/prepare_eval_workspace.sh
public/conda/eval/bin/python 26210880/symreg_experiments/eval_workspace/eval.py /path/to/output_hf --split dev --tp 1 --enforce-eager
```

## Practical Notes

- Current CPU machine has no CUDA; do not expect vLLM or Megatron training to run here.
- `public/conda/eval` has vLLM but lacks Ray; system Python has Ray but lacks vLLM.
- `Qwen3-VL-8B` scripts use `qwen3-8B.sh` with `MODEL_ARGS_ROTARY_BASE=5000000`.
- The RL reward depends on valid tool-call output. If early rewards are all zero, first improve prompt/SFT before RL.
