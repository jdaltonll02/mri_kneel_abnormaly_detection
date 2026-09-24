"""Builds the preprocessed slice cache on /data from a raw competition download.

Why: raw DICOMs (~400GB extracted) only fit on node-local /scratch, which is
wiped on reboot (it happened -- see docs/DATA.md) and pins every job to one
node. The cache stores, per series, exactly what dicom_io.series_to_array()
produces (decode -> uniform subsample to max_slices -> per-series percentile
clip -> resize), as float16 (S, image_size, image_size) .npy files -- small
enough for the persistent /data quota, readable from any node, and it skips
DICOM decode during training. The final 3-channel/ImageNet step still runs at
load time (dicom_io.array_to_model_input), so cached and live inputs differ
only by float16 rounding. Inference (and the Kaggle notebook) still decodes
DICOMs directly.

Resumable: series whose .npy already exists are skipped, so a preempted job
just picks up where it stopped. The manifest (preprocessing params + counts)
is written last; StudyDataset refuses a cache without a complete, matching
manifest.

Usage: python scripts/build_slice_cache.py --src <download dir with train_series.csv + train_series/> [--workers N]
"""
import argparse
import json
import os
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from knee_mri.data import dicom_io
from knee_mri.data.dataset import CACHE_MANIFEST, cache_preprocessing_params, cache_series_path
from knee_mri.data.view_routing import load_series_table
from knee_mri.utils.config import DEFAULT_CONFIG_PATH, load_config_with_overrides
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)

_worker_state = {}


def _init_worker(dicom_root, cache_dir, max_slices, image_size, percentile_clip):
    import torch

    torch.set_num_threads(1)  # parallelism comes from the process pool
    _worker_state.update(
        dicom_root=Path(dicom_root), cache_dir=Path(cache_dir), max_slices=max_slices,
        image_size=image_size, percentile_clip=tuple(percentile_clip),
    )


def _build_one(task):
    """Returns (study_id, series_id, status, n_slices, nbytes). status: built | skipped | failed."""
    study_id, series_id = task
    st = _worker_state
    out = cache_series_path(st["cache_dir"], study_id, series_id)
    if out.exists():
        return study_id, series_id, "skipped", None, out.stat().st_size
    try:
        dicom_paths = sorted((st["dicom_root"] / str(study_id) / str(series_id)).glob("*.dcm"))
        raw = dicom_io.load_series_slices(dicom_paths, st["max_slices"]) if dicom_paths else []
        if not raw:
            return study_id, series_id, "failed", 0, 0
        arr = dicom_io.series_to_array(raw, st["image_size"], st["percentile_clip"]).numpy().astype(np.float16)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp-{os.getpid()}")
        with open(tmp, "wb") as f:
            np.save(f, arr)
        tmp.replace(out)  # atomic: a killed job never leaves a truncated .npy behind
        return study_id, series_id, "built", arr.shape[0], out.stat().st_size
    except Exception as e:  # one bad series must not kill a multi-hour build
        log.warning("Series %s/%s failed: %s", study_id, series_id, e)
        return study_id, series_id, "failed", 0, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--src", required=True, help="Competition download dir (train_series.csv, train_series/, ...)")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    args = parser.parse_args()

    cfg = load_config_with_overrides(args.config, args.override)
    src = Path(args.src)
    cache_dir = Path(cfg.paths.slice_cache_dir)
    raw_dir = Path(cfg.paths.raw_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # The small metadata CSVs go to the persistent raw_dir, so training needs
    # nothing from the staging download once the cache exists.
    for csv in sorted(src.glob("*.csv")):
        shutil.copy2(csv, raw_dir / csv.name)
        log.info("Copied %s -> %s", csv.name, raw_dir)

    manifest_path = cache_dir / CACHE_MANIFEST
    if manifest_path.exists():
        manifest_path.unlink()  # (re)building: invalidate until this run finishes

    series_df = load_series_table(src / cfg.paths.train_series_csv, cfg)
    tasks = list(zip(series_df["study_id"], series_df["series_id"]))
    params = cache_preprocessing_params(cfg)
    log.info("Building slice cache for %d series with %d workers -> %s (%s)", len(tasks), args.workers, cache_dir, params)

    counts = {"built": 0, "skipped": 0, "failed": 0}
    failed, total_bytes, t0 = [], 0, time.time()
    init_args = (src / cfg.paths.dicom_root, cache_dir, params["max_slices_per_series"], params["image_size"], params["percentile_clip"])
    with Pool(args.workers, initializer=_init_worker, initargs=init_args) as pool:
        for i, (study_id, series_id, status, n_slices, nbytes) in enumerate(pool.imap_unordered(_build_one, tasks, chunksize=8), 1):
            counts[status] += 1
            total_bytes += nbytes
            if status == "failed":
                failed.append(f"{study_id}/{series_id}")
            if i % 500 == 0 or i == len(tasks):
                rate = i / max(time.time() - t0, 1e-6)
                log.info("%d/%d series (%s) | %.1f GB | %.1f series/s, ETA %.0f min",
                         i, len(tasks), counts, total_bytes / 1e9, rate, (len(tasks) - i) / rate / 60)

    manifest = {
        "preprocessing": params,
        "complete": True,
        "dtype": "float16",
        "n_series": len(tasks),
        "counts": counts,
        "failed_series": failed,
        "total_bytes": total_bytes,
        "source": str(src),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Done: %s, %.1f GB, %d series with no decodable slices. Manifest: %s",
             counts, total_bytes / 1e9, len(failed), manifest_path)


if __name__ == "__main__":
    main()
