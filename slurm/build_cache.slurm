#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-build-cache
#SBATCH --account=en09
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos  # CPU-only: DICOM decode + resize, no GPU needed
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G   # ~1GB per worker is plenty; t9-20 has little unallocated memory, bigger requests queue for days
#SBATCH --time=08:00:00
#SBATCH --nodelist=babel-o9-24  # data_root lives on THIS node's /scratch (configs/base.yaml); override with sbatch --nodelist only after rebuilding the data there
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/build_cache_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/build_cache_%j.err
#SBATCH --requeue          # resumable: already-built series are skipped
#SBATCH --open-mode=append

# Builds the slice cache (cfg.paths.slice_cache_dir) and
# copies the competition CSVs to cfg.paths.raw_dir, from a raw download staged
# on this node's /scratch. See scripts/build_slice_cache.py and docs/DATA.md.
#
# Usage: sbatch slurm/build_cache.slurm [--src /scratch/jgibson2/rsna_challenge/raw_staging] [--override ...]
set -euo pipefail
mkdir -p /home/jgibson2/projects/rsna_challenge/slurm/logs

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee
export PYTHONUNBUFFERED=1  # stream logs live; block-buffered otherwise under SLURM

cd /home/jgibson2/projects/rsna_challenge
SRC=/scratch/jgibson2/rsna_challenge/raw_staging
if [ "${1:-}" = "--src" ]; then SRC=$2; shift 2; fi
python scripts/build_slice_cache.py --config configs/base.yaml --src "$SRC" --workers "${SLURM_CPUS_PER_TASK:-16}" "$@"
