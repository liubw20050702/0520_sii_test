#!/usr/bin/env bash
# End-to-end RAFT pipeline: build prompts -> generate -> score -> top-K -> SFT.
# Each stage is overrideable via env vars and idempotent.
set -xeuo pipefail

WORKDIR=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}

MAX_SAMPLES=${MAX_SAMPLES:--1}
N_SAMPLES=${N_SAMPLES:-8}
TOP_K=${TOP_K:-1}

STAGE=${STAGE:-all}                    # all | A | B | C | D

if [[ "${STAGE}" == "all" || "${STAGE}" == "A_pre" || "${STAGE}" == "A" ]]; then
    "${PY}" "${WORKDIR}/data/build_prompts.py" \
        --out "${WORKDIR}/data/prompts.parquet" \
        --max_samples "${MAX_SAMPLES}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "A" ]]; then
    N_SAMPLES="${N_SAMPLES}" \
    PROMPTS="${WORKDIR}/data/prompts.parquet" \
    OUT="${WORKDIR}/data/gen.parquet" \
    bash "${WORKDIR}/scripts/run_generate.sh"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "B" ]]; then
    "${PY}" "${WORKDIR}/reward/score.py" \
        --gen "${WORKDIR}/data/gen.parquet" \
        --out "${WORKDIR}/data/scored.parquet"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "C" ]]; then
    "${PY}" "${WORKDIR}/select/topk_to_sft.py" \
        --scored "${WORKDIR}/data/scored.parquet" \
        --out "${WORKDIR}/data/raft_train.parquet" \
        --k "${TOP_K}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "D" ]]; then
    bash "${WORKDIR}/scripts/run_sft.sh"
fi
