#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-infer
#SBATCH --account=en09
#SBATCH --partition=preempt  # `debug` no longer exists post-maintenance; this account only holds preempt_qos -- see weak_labels.slurm
#SBATCH --qos=preempt_qos  # must be explicit: sbatch rejects these jobs ("Invalid qos specification") without it
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --nodelist=babel-t9-20  # data lives on this node's local /scratch NVMe -- see configs/base.yaml
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/infer_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/infer_%j.err

# Usage: sbatch slurm/infer.slurm --checkpoint /path/to/best.pt [--test-dir ... --output ...]
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee

export HF_HOME=/data/user_data/jgibson2/huggingface

cd /home/jgibson2/projects/rsna_challenge
python -m knee_mri.infer "$@"
