#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-validate-labeler
#SBATCH --account=en09
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos  # CPU-only QOS on the preempt partition -- no GPU needed for this job
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --nodelist=babel-o9-24  # data_root lives on THIS node's /scratch (configs/base.yaml); override with sbatch --nodelist only after rebuilding the data there
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/validate_labeler_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/validate_labeler_%j.err
#SBATCH --requeue          # preempt partition: requeue on preemption; the job resumes from its own checkpoint/cache
#SBATCH --open-mode=append # keep the pre-preemption log instead of truncating it on requeue

# API-bound, not GPU-bound -- runs under preempt_cpu_qos (see weak_labels.slurm).
#
# Requires ANTHROPIC_API_KEY or GOOGLE_APPLICATION_CREDENTIALS/GCP_PROJECT_ID/
# GCP_LOCATION, matching configs/base.yaml's weak_labels.provider (see
# weak_labels.slurm's .env note).
# Usage: sbatch slurm/validate_labeler.slurm --gold-csv <path> --output-dir <path> \
#          [--unlabeled-reports-csv <path>]
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

if [ -f /home/jgibson2/projects/rsna_challenge/.env ]; then
  set -a
  source /home/jgibson2/projects/rsna_challenge/.env
  set +a
fi

# Which credentials are required depends on configs/base.yaml's
# weak_labels.provider -- check for either provider's credentials rather
# than hardcoding Anthropic, since the default provider is vertex_ai.
if [ -z "${ANTHROPIC_API_KEY:-}" ] && [ -z "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]; then
  echo "Neither ANTHROPIC_API_KEY nor GOOGLE_APPLICATION_CREDENTIALS is set -- put the one matching configs/base.yaml's weak_labels.provider in .env at the repo root, or export it before submitting this job." >&2
  exit 1
fi

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee
export PYTHONUNBUFFERED=1  # stream logs live; block-buffered otherwise under SLURM

cd /home/jgibson2/projects/rsna_challenge
python -m knee_mri.weak_labels.validate_labeler --config configs/base.yaml "$@"
