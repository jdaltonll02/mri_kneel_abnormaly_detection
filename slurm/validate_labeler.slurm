#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-validate-labeler
#SBATCH --account=en09
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --nodelist=babel-t9-20  # data lives on this node's local /scratch NVMe -- see configs/base.yaml
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/validate_labeler_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/validate_labeler_%j.err

# Requires ANTHROPIC_API_KEY (see weak_labels.slurm).
# Usage: sbatch slurm/validate_labeler.slurm --gold-csv <path> --output-dir <path> \
#          [--unlabeled-reports-csv <path>]
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "ANTHROPIC_API_KEY is not set -- export it before submitting this job." >&2
  exit 1
fi

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee

cd /home/jgibson2/projects/rsna_challenge
python -m knee_mri.weak_labels.validate_labeler --config configs/base.yaml "$@"
