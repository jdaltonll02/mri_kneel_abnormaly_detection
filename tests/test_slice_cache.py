"""The /data slice cache must reproduce the live DICOM pipeline: training
reads the cache, but inference (and the Kaggle notebook) decodes DICOMs, so
any drift between the two is a train/test mismatch. Also checks the cache
refuses to load when built with different preprocessing settings.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from knee_mri.data.dataset import CACHE_MANIFEST, StudyDataset
from knee_mri.data.synthetic import generate_synthetic_dataset
from knee_mri.data.view_routing import load_series_table, resolve_adapter_groups
from knee_mri.utils.config import DEFAULT_CONFIG_PATH, load_config_with_overrides

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache_test")
    src = root / "download"
    # 40 slices max with max_slices_per_series=8 exercises the uniform subsample.
    generate_synthetic_dataset(src, n_studies=3, n_gold_labeled=3, slices_per_series_range=(10, 40), image_hw=(48, 40))
    overrides = [f"paths.data_root={root / 'data'}", "slices.image_size=56", "slices.max_slices_per_series=8"]
    cmd = [sys.executable, str(REPO / "scripts" / "build_slice_cache.py"), "--src", str(src), "--workers", "2"]
    for o in overrides:
        cmd += ["--override", o]
    subprocess.run(cmd, check=True, cwd=REPO)
    cfg = load_config_with_overrides(str(DEFAULT_CONFIG_PATH), overrides + [f"paths.raw_dir={src}"])
    return cfg, src


def _datasets(cfg, src):
    series_df = load_series_table(src / "train_series.csv", cfg)
    adapter_map, _ = resolve_adapter_groups(series_df, cfg)
    ids = series_df["study_id"].unique().tolist()
    live = StudyDataset(cfg, ids, adapter_key_for_view_key=adapter_map, series_df=series_df)
    cached = StudyDataset(cfg, ids, adapter_key_for_view_key=adapter_map, series_df=series_df,
                          slice_cache_dir=cfg.paths.slice_cache_dir)
    return live, cached


def test_cache_matches_live_dicom_pipeline(built):
    cfg, src = built
    live, cached = _datasets(cfg, src)
    assert len(live) == len(cached) > 0
    n_series = 0
    for i in range(len(live)):
        a, b = live[i], cached[i]
        assert a["views"].keys() == b["views"].keys()
        for key in a["views"]:
            for ta, tb in zip(a["views"][key], b["views"][key]):
                assert ta.shape == tb.shape and ta.shape[1:] == (3, 56, 56) and ta.shape[0] <= 8
                # only difference is float16 storage of [0,1] values (/std -> ~1e-3)
                torch.testing.assert_close(tb, ta, rtol=0, atol=5e-3)
                n_series += 1
    assert n_series > 0


def test_cache_with_different_preprocessing_is_rejected(built):
    cfg, src = built
    stale = load_config_with_overrides(
        str(DEFAULT_CONFIG_PATH),
        [f"paths.data_root={Path(cfg.paths.data_root)}", "slices.image_size=64", "slices.max_slices_per_series=8"],
    )
    series_df = load_series_table(src / "train_series.csv", stale)
    with pytest.raises(ValueError, match="rebuild"):
        StudyDataset(stale, series_df["study_id"].unique().tolist(), series_df=series_df,
                     slice_cache_dir=stale.paths.slice_cache_dir)


def test_builder_copies_csvs_and_writes_complete_manifest(built):
    cfg, _ = built
    manifest = json.loads((Path(cfg.paths.slice_cache_dir) / CACHE_MANIFEST).read_text())
    assert manifest["complete"] and manifest["counts"]["failed"] == 0
    assert (Path(cfg.paths.data_root) / "raw" / "train_series.csv").exists()
