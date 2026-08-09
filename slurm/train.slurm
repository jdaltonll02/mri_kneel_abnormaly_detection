#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-train
#SBATCH --account=en09
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --nodelist=babel-t9-20  # data lives on this node's local /scratch NVMe -- see configs/base.yaml
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/train_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/train_%j.err

# Usage: sbatch slurm/train.slurm [--override key.path=value ...]
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee

export HF_HOME=/data/user_data/jgibson2/huggingface
export WANDB_DIR=/scratch/jgibson2/rsna_challenge/wandb

cd /home/jgibson2/projects/rsna_challenge
python -m knee_mri.train --config configs/base.yaml "$@"
