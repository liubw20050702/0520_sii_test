#!/bin/bash
set -euo pipefail

# SGLang teacher for heterogeneous OPD:
#   teacher: Qwen3-VL-30B-A3B-Thinking-FP8
#   student: Qwen3-VL-8B-Thinking
#
# The OPD reward path sends the student's on-policy token sequence to
# /generate with max_new_tokens=0 and return_logprob=True, then converts the
# returned token logprobs into sample.teacher_log_probs.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
TEACHER_MODEL_PATH=${TEACHER_MODEL_PATH:-${ROOT_DIR}/public/modelQwen/Qwen3-VL-30B-A3B-Thinking-FP8}
TEACHER_HOST=${TEACHER_HOST:-0.0.0.0}
TEACHER_IP=${TEACHER_IP:-127.0.0.1}
TEACHER_PORT=${TEACHER_PORT:-13141}
TEACHER_TP=${TEACHER_TP:-2}
TEACHER_GPUS=${TEACHER_GPUS:-2,3}
TEACHER_MEM_FRACTION_STATIC=${TEACHER_MEM_FRACTION_STATIC:-0.8}
TEACHER_CHUNKED_PREFILL_SIZE=${TEACHER_CHUNKED_PREFILL_SIZE:-4096}
LOG_DIR=${LOG_DIR:-${ROOT_DIR}/26210880/symreg_experiments/outputs/sglang_teacher_qwen3vl30b_fp8/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/teacher_$(date -u +%Y%m%d_%H%M%S).log}

if [ ! -d "${TEACHER_MODEL_PATH}" ]; then
  echo "Missing teacher model path: ${TEACHER_MODEL_PATH}"
  exit 1
fi

mkdir -p "${LOG_DIR}"

echo "Starting SGLang teacher:"
echo "  model=${TEACHER_MODEL_PATH}"
echo "  url=http://${TEACHER_IP}:${TEACHER_PORT}/generate"
echo "  gpus=${TEACHER_GPUS}"
echo "  log=${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${TEACHER_GPUS}" python3 -m sglang.launch_server \
  --model-path "${TEACHER_MODEL_PATH}" \
  --host "${TEACHER_HOST}" \
  --port "${TEACHER_PORT}" \
  --tp "${TEACHER_TP}" \
  --chunked-prefill-size "${TEACHER_CHUNKED_PREFILL_SIZE}" \
  --mem-fraction-static "${TEACHER_MEM_FRACTION_STATIC}" \
  > "${LOG_FILE}" 2>&1 &

TEACHER_PID=$!
echo "Teacher pid=${TEACHER_PID}"

until curl -sf "http://${TEACHER_IP}:${TEACHER_PORT}/health_generate" >/dev/null; do
  if ! kill -0 "${TEACHER_PID}" 2>/dev/null; then
    echo "Teacher process exited. Last log lines:"
    tail -n 80 "${LOG_FILE}" || true
    exit 1
  fi
  echo "Waiting for teacher server..."
  tail -n 10 "${LOG_FILE}" || true
  sleep 5
done

curl -s "http://${TEACHER_IP}:${TEACHER_PORT}/get_model_info" || true
echo
echo "Teacher ready: http://${TEACHER_IP}:${TEACHER_PORT}/generate"
echo "Keep this process running while OPD trains."
wait "${TEACHER_PID}"
