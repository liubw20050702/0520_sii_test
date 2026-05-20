#!/bin/bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
EVAL_WORKDIR=${EVAL_WORKDIR:-${ROOT_DIR}/26210880/symreg_experiments/eval_workspace}

mkdir -p "${EVAL_WORKDIR}"
cp "${ROOT_DIR}/public/eval.py" "${EVAL_WORKDIR}/eval.py"

if [ ! -e "${EVAL_WORKDIR}/data" ]; then
  ln -s "${ROOT_DIR}/public/data" "${EVAL_WORKDIR}/data"
fi

mkdir -p "${EVAL_WORKDIR}/eval_outputs"
echo "Prepared ${EVAL_WORKDIR}"
echo "Example:"
echo "  ${ROOT_DIR}/public/conda/eval/bin/python ${EVAL_WORKDIR}/eval.py /path/to/hf_model --split dev --tp 1 --enforce-eager"
