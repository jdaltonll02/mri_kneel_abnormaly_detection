#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-download
#SBATCH --account=en09
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos  # CPU-only QOS on the preempt partition -- no GPU needed for this job
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00  # took 1h55m on 2026-09-24; short limit backfills sooner on busy nodes
#SBATCH --nodelist=babel-m5-24  # data_root lives on THIS node's /scratch (configs/base.yaml); override with sbatch --nodelist only after rebuilding the data there
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/download_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/download_%j.err

# Downloads the ~250GB competition archive via kagglehub into this node's
# node-local /scratch (staging only -- ~650GB peak, too big for /data, and
# wiped on reboot). Follow with slurm/build_cache.slurm on the SAME node to
# build the slice cache in data_root (same node's /scratch). Requires ~/.kaggle/kaggle.json.
#
# Usage: sbatch slurm/download_data.slurm [--output-dir <staging dir>]
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee
export PYTHONUNBUFFERED=1  # stream logs live; block-buffered otherwise under SLURM

cd /home/jgibson2/projects/rsna_challenge
OUT=/scratch/jgibson2/rsna_challenge/raw_staging
if [ "${1:-}" = "--output-dir" ]; then OUT=$2; shift 2; fi
python scripts/download_data.py --config configs/base.yaml --output-dir "$OUT" "$@"
