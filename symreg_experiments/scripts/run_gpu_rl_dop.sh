#!/bin/bash
set -euo pipefail

# This repository exposes OPD (on-policy distillation), not a DOP/DPO trainer.
# Keep this alias because "DOP" is easy to typo when referring to OPD.

ROOT_DIR=${ROOT_DIR:-/inspire/qb-ilm2/project/26summer-camp-21}
echo "No DOP estimator is implemented in Slime; running OPD instead."
exec bash "${ROOT_DIR}/26210880/symreg_experiments/scripts/run_gpu_rl_opd.sh"
