#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-download
#SBATCH --account=en09
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos  # CPU-only QOS on the preempt partition -- no GPU needed for this job
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --nodelist=babel-t9-20  # data lives on this node's local /scratch NVMe -- see configs/base.yaml
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/download_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/download_%j.err

# Downloads the ~250GB competition dataset via kagglehub, straight to
# cfg.paths.raw_dir (never the home directory -- see docs/DATA.md for the
# peak-disk-usage warning). Requires ~/.kaggle/kaggle.json.
#
# Usage: sbatch slurm/download_data.slurm
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee

cd /home/jgibson2/projects/rsna_challenge
python scripts/download_data.py --config configs/base.yaml
