"""Downloads the real RSNA Knee MRI Abnormality Detection competition data via
kagglehub, straight to cfg.paths.raw_dir (never the home directory -- this
dataset is large, see the warning below).

Requires ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY env vars) and
having accepted the competition rules on kaggle.com.

WARNING: this competition's data is large (order ~250GB). kagglehub downloads
the full archive, extracts it, then deletes the archive -- so peak disk usage
during extraction is roughly archive_size + extracted_size at once. Check
free space on cfg.paths.raw_dir's filesystem before running (`df -h`) and
leave comfortable headroom; if space runs out mid-extraction you'll need to
clean up and retry, not just resume.

Usage: python scripts/download_data.py [--config configs/base.yaml]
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
    parser.add_argument("--output-dir", default=None, help="Defaults to cfg.paths.raw_dir")
    args = parser.parse_args()

    cfg = load_config_with_overrides(args.config)
    output_dir = args.output_dir or cfg.paths.raw_dir

    log.info("Downloading %s to %s (this can take a long time -- see module docstring)", COMPETITION_HANDLE, output_dir)
    path = kagglehub.competition_download(COMPETITION_HANDLE, output_dir=output_dir)
    log.info("Done. Competition files at: %s", path)


if __name__ == "__main__":
    main()
