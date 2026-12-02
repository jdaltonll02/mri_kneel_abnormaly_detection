#!/usr/bin/env bash
#SBATCH --job-name=knee-mri-prepare-data
#SBATCH --account=en09
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos  # CPU-only: download + DICOM decode, no GPU needed
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00        # 2026-12-01 on w9-32: download 59 min + extract ~1.5h + cache ~30 min at 8 workers = ~3h; 3h limit timed out at 86%
#SBATCH --output=/home/jgibson2/projects/rsna_challenge/slurm/logs/prepare_data_%j.out
#SBATCH --error=/home/jgibson2/projects/rsna_challenge/slurm/logs/prepare_data_%j.err

# Download the competition data and build the slice cache, in one job, on
# whatever node SLURM picks.
#
#   1. Check this node's /scratch has room for the download (~800GB peak:
#      kagglehub keeps the ~265GB archive next to ~400-500GB of extracted
#      DICOMs). SLURM can't schedule on free /scratch (TmpDisk=0 on Babel), so
#      if there isn't room, resubmit this job with this node excluded and exit.
#   2. Download into a per-job staging dir on /scratch.
#   3. Build the slice cache into cfg.paths.slice_cache_dir (persistent /data,
#      readable from every node) and copy the CSVs + the small test_series/
#      into cfg.paths.raw_dir.
#   4. Delete the staging dir, always, even on failure: /scratch is shared and
#      a half-download can't be resumed anyway.
#
# The cache build is resumable (built series are skipped), so a rerun after a
# failure or preemption only re-pays the download.
#
# Usage: sbatch slurm/prepare_data.slurm [--override key.path=value ...]
set -euo pipefail
REPO=/home/jgibson2/projects/rsna_challenge
mkdir -p "$REPO/slurm/logs"

NEED_GB=${PREP_NEED_GB:-850}
EXCLUDE=${PREP_EXCLUDE:-}
HOST=$(hostname -s)
mkdir -p /scratch/jgibson2
AVAIL_GB=$(df --output=avail -BG /scratch | tail -1 | tr -dc '0-9')
echo "$(date) node=$HOST /scratch avail=${AVAIL_GB}G need=${NEED_GB}G"

if [ "$AVAIL_GB" -lt "$NEED_GB" ]; then
  EXCLUDE=${EXCLUDE:+$EXCLUDE,}$HOST
  if [ "$(echo "$EXCLUDE" | tr ',' '\n' | wc -l)" -gt 20 ]; then
    echo "Gave up: 20 nodes without ${NEED_GB}G free on /scratch (excluded: $EXCLUDE)" >&2
    exit 1
  fi
  echo "Not enough /scratch on $HOST -- resubmitting with --exclude=$EXCLUDE"
  sbatch --exclude="$EXCLUDE" --export=ALL,PREP_EXCLUDE="$EXCLUDE",PREP_NEED_GB="$NEED_GB" \
    "$REPO/slurm/prepare_data.slurm" "$@"
  exit 0
fi

STAGE=/scratch/jgibson2/rsna_challenge/staging_${SLURM_JOB_ID}
cleanup() { echo "$(date) removing staging dir $STAGE"; rm -rf "$STAGE"; }
trap cleanup EXIT

source /home/jgibson2/miniconda3/etc/profile.d/conda.sh
conda activate rsna-knee
export PYTHONUNBUFFERED=1  # stream logs live; block-buffered otherwise under SLURM
cd "$REPO"

echo "$(date) downloading to $STAGE"
python scripts/download_data.py --config configs/base.yaml --output-dir "$STAGE"

echo "$(date) building slice cache"
python scripts/build_slice_cache.py --config configs/base.yaml --src "$STAGE" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"

# Local inference (slurm/infer.slurm) decodes DICOMs, so keep the tiny public
# test set (3 studies) next to the CSVs.
OVR=(); args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  [ "${args[i]}" = "--override" ] && OVR+=("${args[i + 1]}")
done
RAW_DIR=$(python -c "import sys; from knee_mri.utils.config import load_config_with_overrides as L; print(L('configs/base.yaml', sys.argv[1:]).paths.raw_dir)" "${OVR[@]}")
if [ -d "$STAGE/test_series" ]; then
  rm -rf "$RAW_DIR/test_series" && cp -r "$STAGE/test_series" "$RAW_DIR/"
fi
echo "$(date) done: cache + CSVs + test_series under $(dirname "$RAW_DIR")"
