#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-weak-labels
#SBATCH --account=en09
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --nodelist=babel-t9-20  # data lives on this node's local /scratch NVMe -- see configs/base.yaml
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/weak_labels_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/weak_labels_%j.err

# API-bound, not GPU-bound -- runs on the CPU partition.
# Requires ANTHROPIC_API_KEY to be set in your environment before submitting
# (e.g. `export ANTHROPIC_API_KEY=...` in ~/.bashrc, or `ant auth login`).
#
# Usage: sbatch slurm/weak_labels.slurm --reports-csv <path> --output <path>
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "ANTHROPIC_API_KEY is not set -- export it before submitting this job." >&2
  exit 1
fi

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee

cd /home/jgibson2/projects/rsna_challenge
python -m knee_mri.weak_labels.llm_labeler --config configs/base.yaml "$@"
