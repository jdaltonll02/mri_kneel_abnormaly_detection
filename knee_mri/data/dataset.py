"""StudyDataset: one __getitem__ = one study -> {adapter_key: [series_slice_tensors]}.

Variable slice counts per series and variable series counts (including zero)
per adapter_key across studies are handled WITHOUT padding assumptions: each
study's item is a dict keyed by whichever adapter_keys it actually has, each
value a list of (n_slices_i, 3, H, W) tensors (one per series under that key).
collate_studies keeps a batch as a list of such dicts rather than stacking --
stacking would force a fixed (series, view) shape that doesn't exist here.
The model's forward pass is what flattens slices across the whole batch for
one backbone call; see models/fusion.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from knee_mri.data import dicom_io
from knee_mri.data.view_routing import build_study_view_table, load_series_table, resolve_adapter_groups
from knee_mri.utils.config import label_names
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)

CACHE_MANIFEST = "manifest.json"


def cache_preprocessing_params(cfg):
    """Everything that changes what series_to_array() produces. A slice cache
    built with different values is stale -- StudyDataset refuses to use it."""
    return {
        "max_slices_per_series": int(cfg.slices.max_slices_per_series),
        "image_size": int(cfg.slices.image_size),
        "percentile_clip": [float(x) for x in cfg.slices.percentile_clip],
        "slice_sort": "natural_v1",  # bump if dicom_io's slice ordering/subsampling changes
    }


def cache_series_path(cache_dir, study_id, series_id):
    return Path(cache_dir) / str(study_id) / f"{series_id}.npy"


class StudyDataset(Dataset):
    def __init__(self, cfg, study_ids, labels_df=None, adapter_key_for_view_key=None, series_df=None,
                 slice_cache_dir=None):
        """
        study_ids: list[str] of StudyInstanceUIDs to include (defines dataset order/length).
        labels_df: optional DataFrame indexed by StudyInstanceUID with gold label columns
            + `label_source` columns (see losses.py); None for pure-inference datasets.
        adapter_key_for_view_key: dict from view_routing.resolve_adapter_groups; if None,
            it's computed from series_df (pass a shared one across train/val to keep a
            consistent adapter vocabulary).
        series_df: output of view_routing.load_series_table.
        slice_cache_dir: optional dir built by scripts/build_slice_cache.py. If
            given, series load from its preprocessed .npy files instead of
            decoding DICOMs (training/validation only -- inference, like the
            Kaggle notebook, always decodes DICOMs).
        """
        self.cfg = cfg
        self.dicom_root = Path(cfg.paths.raw_dir) / cfg.paths.dicom_root
        self.max_slices = cfg.slices.max_slices_per_series
        self.image_size = cfg.slices.image_size
        self.percentile_clip = tuple(cfg.slices.percentile_clip)
        self.mean = tuple(cfg.slices.imagenet_mean)
        self.std = tuple(cfg.slices.imagenet_std)
        self.labels = label_names(cfg)

        self.slice_cache_dir = Path(slice_cache_dir) if slice_cache_dir else None
        if self.slice_cache_dir is not None:
            manifest_path = self.slice_cache_dir / CACHE_MANIFEST
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"No {CACHE_MANIFEST} in {self.slice_cache_dir} -- build the cache with "
                    f"scripts/build_slice_cache.py (slurm/build_cache.slurm), or disable training.use_slice_cache."
                )
            manifest = json.loads(manifest_path.read_text())
            expected = cache_preprocessing_params(cfg)
            if manifest.get("preprocessing") != expected:
                raise ValueError(
                    f"Slice cache at {self.slice_cache_dir} was built with preprocessing "
                    f"{manifest.get('preprocessing')}, but the config needs {expected} -- rebuild it."
                )
            if not manifest.get("complete"):
                raise ValueError(f"Slice cache at {self.slice_cache_dir} is incomplete -- finish building it first.")

        if adapter_key_for_view_key is None:
            adapter_key_for_view_key, _ = resolve_adapter_groups(series_df, cfg)
        self.adapter_key_for_view_key = adapter_key_for_view_key
        self.study_view_table = build_study_view_table(series_df, adapter_key_for_view_key)

        self.study_ids = [s for s in study_ids if s in self.study_view_table]
        dropped = len(study_ids) - len(self.study_ids)
        if dropped:
            log.warning("%d/%d study_ids have no series in train_series.csv -- dropped", dropped, len(study_ids))

        self.labels_df = labels_df.set_index(cfg.labels.study_col) if labels_df is not None else None

    def __len__(self):
        return len(self.study_ids)

    def _load_series(self, study_id, series_id):
        if self.slice_cache_dir is not None:
            path = cache_series_path(self.slice_cache_dir, study_id, series_id)
            if not path.exists():  # builder found no decodable slices for this series
                return None
            arr = torch.from_numpy(np.load(path))
            return dicom_io.array_to_model_input(arr, self.mean, self.std)
        series_dir = self.dicom_root / study_id / series_id
        dicom_paths = sorted(series_dir.glob("*.dcm"))
        if not dicom_paths:
            log.warning("No DICOM files found under %s -- skipping series", series_dir)
            return None
        raw_slices = dicom_io.load_series_slices(dicom_paths, self.max_slices)
        if not raw_slices:
            log.warning("All slices in series %s/%s failed to decode -- skipping series", study_id, series_id)
            return None
        arr = dicom_io.series_to_array(raw_slices, self.image_size, self.percentile_clip)
        return dicom_io.array_to_model_input(arr, self.mean, self.std)  # (n_slices, 3, H, W)

    def __getitem__(self, idx):
        study_id = self.study_ids[idx]
        views = self.study_view_table[study_id]

        item = {"study_id": study_id, "views": {}}
        for adapter_key, series_ids in views.items():
            series_tensors = []
            for series_id in series_ids:
                t = self._load_series(study_id, series_id)
                if t is not None:
                    series_tensors.append(t)
            if series_tensors:
                item["views"][adapter_key] = series_tensors

        if self.labels_df is not None and study_id in self.labels_df.index:
            row = self.labels_df.loc[study_id]
            targets, sources = [], []
            for lbl in self.labels:
                val = row.get(lbl, np.nan)
                is_missing = pd.isna(val)
                src = row.get(f"{lbl}__source", "gold") if not is_missing else "missing"
                targets.append(float(val) if not is_missing else 0.0)
                sources.append(src)
            item["targets"] = torch.tensor(targets, dtype=torch.float32)
            item["label_sources"] = sources
        else:
            item["targets"] = torch.full((len(self.labels),), float("nan"))
            item["label_sources"] = ["missing"] * len(self.labels)

        return item


def collate_studies(batch):
    """Keeps the batch as a list of per-study dicts (no stacking/padding) --
    the model's forward pass flattens slices across the batch itself. This
    lets studies with wildly different series/slice counts coexist in one
    batch without imputing fake empty views.
    """
    return list(batch)
