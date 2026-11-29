#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-train
#SBATCH --account=en09
#SBATCH --partition=preempt  # `general` needs the `normal` QOS; this account (en09) only holds preempt_qos -- see weak_labels.slurm
#SBATCH --qos=preempt_qos  # must be explicit: sbatch rejects these jobs ("Invalid qos specification") without it
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --nodelist=babel-m5-24  # data_root lives on THIS node's /scratch (configs/base.yaml); override with sbatch --nodelist only after rebuilding the data there
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/train_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/train_%j.err
#SBATCH --requeue          # preempt partition: requeue on preemption; the job resumes from its own checkpoint/cache
#SBATCH --open-mode=append # keep the pre-preemption log instead of truncating it on requeue

# Usage: sbatch slurm/train.slurm [--override key.path=value ...]
# Multi-GPU: override --gres at submit time, e.g.
#   sbatch --gres=gpu:2 slurm/train.slurm [--override key.path=value ...]
# train.py auto-detects the GPU count via torchrun (see below) and switches
# to DistributedDataParallel whenever more than one GPU is allocated --
# no other flags needed. See knee_mri/train.py's module docstring.
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee
export PYTHONUNBUFFERED=1  # stream logs live; block-buffered otherwise under SLURM

export HF_HOME=/data/user_data/jgibson2/huggingface
export WANDB_DIR=/scratch/jgibson2/rsna_challenge/wandb

# SLURM_GPUS_ON_NODE reflects however many GPUs --gres=gpu:N actually
# allocated on this node; nvidia-smi is a fallback if that var isn't set.
# torchrun with --nproc_per_node=1 is a correct, harmless no-op (still sets
# WORLD_SIZE=1, so train.py's single-process path runs unchanged) -- so this
# is always the launch command regardless of GPU count.
NPROC_PER_NODE=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
echo "Launching with --nproc_per_node=${NPROC_PER_NODE}"

cd /home/jgibson2/projects/rsna_challenge
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" -m knee_mri.train --config configs/base.yaml "$@"
