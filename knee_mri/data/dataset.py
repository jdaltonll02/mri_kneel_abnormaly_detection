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


class StudyDataset(Dataset):
    def __init__(self, cfg, study_ids, labels_df=None, adapter_key_for_view_key=None, series_df=None):
        """
        study_ids: list[str] of StudyInstanceUIDs to include (defines dataset order/length).
        labels_df: optional DataFrame indexed by StudyInstanceUID with gold label columns
            + `label_source` columns (see losses.py); None for pure-inference datasets.
        adapter_key_for_view_key: dict from view_routing.resolve_adapter_groups; if None,
            it's computed from series_df (pass a shared one across train/val to keep a
            consistent adapter vocabulary).
        series_df: output of view_routing.load_series_table.
        """
        self.cfg = cfg
        self.dicom_root = Path(cfg.paths.raw_dir) / cfg.paths.dicom_root
        self.max_slices = cfg.slices.max_slices_per_series
        self.image_size = cfg.slices.image_size
        self.percentile_clip = tuple(cfg.slices.percentile_clip)
        self.mean = tuple(cfg.slices.imagenet_mean)
        self.std = tuple(cfg.slices.imagenet_std)
        self.labels = label_names(cfg)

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
        series_dir = self.dicom_root / study_id / series_id
        dicom_paths = sorted(series_dir.glob("*.dcm"))
        if not dicom_paths:
            log.warning("No DICOM files found under %s -- skipping series", series_dir)
            return None
        raw_slices = dicom_io.load_series_slices(dicom_paths, self.max_slices)
        if not raw_slices:
            log.warning("All slices in series %s/%s failed to decode -- skipping series", study_id, series_id)
            return None
        lo, hi = dicom_io.compute_series_percentiles(raw_slices, *self.percentile_clip)
        tensors = [
            dicom_io.slice_to_tensor(dicom_io.normalize_slice(s, lo, hi), self.image_size, self.mean, self.std)
            for s in raw_slices
        ]
        return torch.stack(tensors, dim=0)  # (n_slices, 3, H, W)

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
