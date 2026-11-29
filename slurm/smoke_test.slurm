#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-smoke
#SBATCH --account=en09
#SBATCH --partition=preempt  # `debug` no longer exists post-maintenance; this account only holds preempt_qos -- see weak_labels.slurm
#SBATCH --qos=preempt_qos  # must be explicit: sbatch rejects these jobs ("Invalid qos specification") without it
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --nodelist=babel-m5-24  # data_root lives on THIS node's /scratch (configs/base.yaml); override with sbatch --nodelist only after rebuilding the data there
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/smoke_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/smoke_%j.err

set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee
export PYTHONUNBUFFERED=1  # stream logs live; block-buffered otherwise under SLURM

export HF_HOME=/data/user_data/jgibson2/huggingface

cd /home/jgibson2/projects/rsna_challenge
python scripts/smoke_test_model.py "$@"
