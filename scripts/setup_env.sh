#!/usr/bin/env bash
# Creates the `rsna-knee` conda env used by all training/inference/SLURM scripts
# in this repo. Run once per machine: bash scripts/setup_env.sh
set -euo pipefail

ENV_NAME="rsna-knee"

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | grep -qE "^\s*${ENV_NAME}\s"; then
  echo "Conda env '${ENV_NAME}' already exists, skipping creation."
else
  conda create -y -n "${ENV_NAME}" python=3.11
fi

conda activate "${ENV_NAME}"

# Install a matched torch/torchvision cu121 pair explicitly -- installing
# torchvision from plain PyPI can silently resolve to a build compiled
# against a different torch version (breaks torchvision::nms and friends).
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

pip install -r "$(dirname "$0")/../requirements.txt"

pip install -e "$(dirname "$0")/.."

echo "Done. Activate with: conda activate ${ENV_NAME}"
