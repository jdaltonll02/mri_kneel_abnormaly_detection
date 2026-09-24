"""Downloads the real RSNA Knee MRI Abnormality Detection competition data via
kagglehub into a staging dir on node-local /scratch (never the home
directory or /data -- this dataset is large, see the warning below). Then
run scripts/build_slice_cache.py on the same node.

Requires ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY env vars) and
having accepted the competition rules on kaggle.com.

WARNING: this competition's data is large (order ~250GB). kagglehub downloads
the full archive, extracts it, then deletes the archive -- so peak disk usage
during extraction is roughly archive_size + extracted_size at once. Check
free space on cfg.paths.raw_dir's filesystem before running (`df -h`) and
leave comfortable headroom; if space runs out mid-extraction you'll need to
clean up and retry, not just resume.

Usage: python scripts/download_data.py --output-dir <staging dir> [--config configs/base.yaml]
"""
import argparse

import kagglehub

from knee_mri.utils.config import DEFAULT_CONFIG_PATH, load_config_with_overrides
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)

COMPETITION_HANDLE = "rsna-knee-abnormality-detection"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    # Required, no default: cfg.paths.raw_dir is on the /data quota now, and a
    # full ~650GB-peak download there would fill it. Stage on node-local
    # /scratch, then build the cache (scripts/build_slice_cache.py).
    parser.add_argument("--output-dir", required=True,
                        help="Staging dir on node-local /scratch, e.g. /scratch/jgibson2/rsna_challenge/raw_staging")
    args = parser.parse_args()

    cfg = load_config_with_overrides(args.config)
    output_dir = args.output_dir

    log.info("Downloading %s to %s (this can take a long time -- see module docstring)", COMPETITION_HANDLE, output_dir)
    path = kagglehub.competition_download(COMPETITION_HANDLE, output_dir=output_dir)
    log.info("Done. Competition files at: %s", path)


if __name__ == "__main__":
    main()
