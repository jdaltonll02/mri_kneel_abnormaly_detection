"""Inference entrypoint: loads a trained checkpoint and writes submission.csv
matching sample_submission.csv's schema exactly. Designed to mirror the
Kaggle notebook submission constraints: no internet access (backbone weights
must already be cached locally -- see cfg.paths.cache_dir), single backbone
forward pass per adapter_key batched across the whole test set where
possible, and per-study wall-clock logging against the Efficiency Track budget.

Usage: python -m knee_mri.infer --checkpoint /path/to/best.pt [--test-dir ...] [--output ...]
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from knee_mri.data.dataset import StudyDataset, collate_studies
from knee_mri.data.view_routing import apply_adapter_map, load_series_table
from knee_mri.models.fusion import KneeMRIModel
from knee_mri.utils.batch import move_batch_to_device
from knee_mri.utils.config import label_names
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


def load_model_from_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = OmegaConf.create(ckpt["cfg"])
    model = KneeMRIModel(cfg, ckpt["adapter_keys"], ckpt["label_groups"]).to(device)
    model.load_trainable_state_dict({k: v.to(device) for k, v in ckpt["trainable_state_dict"].items()})
    model.eval()
    return model, cfg, ckpt["adapter_map"]


def run_inference(model, dataloader, labels, device):
    """Returns (study_ids, probs (N, n_labels), per_study_latencies)."""
    study_ids, all_probs, latencies = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            device_batch = move_batch_to_device(batch, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            out = model(device_batch)
            flat_logits = model.flat_logits(out, labels)
            probs = torch.sigmoid(flat_logits)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.time() - t0

            probs = probs.cpu().numpy()
            for i, item in enumerate(batch):
                study_ids.append(item["study_id"])
                all_probs.append(probs[i])
                latencies.append(elapsed / len(batch))
    return study_ids, all_probs, latencies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-dir", default=None, help="Defaults to the dir the checkpoint's cfg.paths.raw_dir points at")
    parser.add_argument("--test-series-csv", default=None, help="Defaults to <test-dir>/<cfg.paths.test_series_csv>")
    parser.add_argument("--sample-submission", default=None, help="Defaults to <test-dir>/<cfg.paths.sample_submission_csv>")
    parser.add_argument(
        "--dicom-root", default=None,
        help="Directory name (relative to test-dir) holding <StudyUID>/<SeriesUID>/*.dcm for the test set. "
        "Defaults to cfg.paths.test_dicom_root -- NOT cfg.paths.dicom_root, which is the *training* set's "
        "DICOM folder name and would silently match zero test studies if used here.",
    )
    parser.add_argument("--output", default=None, help="Defaults to <cfg.paths.results_dir>/submission.csv")
    parser.add_argument("--batch-size", type=int, default=None, help="Defaults to cfg.training.studies_per_batch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, adapter_map = load_model_from_checkpoint(args.checkpoint, device)
    labels = label_names(cfg)

    # Checkpoints trained before test_series_csv/test_dicom_root existed in
    # configs/base.yaml won't have them in their embedded cfg snapshot --
    # OmegaConf.select's default keeps older checkpoints working rather than
    # crashing on a missing key.
    test_series_csv_name = OmegaConf.select(cfg, "paths.test_series_csv", default="test_series.csv")
    test_dicom_root_name = OmegaConf.select(cfg, "paths.test_dicom_root", default="test_series")

    test_dir = Path(args.test_dir) if args.test_dir else Path(cfg.paths.raw_dir)
    series_csv = Path(args.test_series_csv) if args.test_series_csv else test_dir / test_series_csv_name
    sample_submission_path = (
        Path(args.sample_submission) if args.sample_submission else test_dir / cfg.paths.sample_submission_csv
    )
    dicom_root = args.dicom_root or test_dicom_root_name
    output_path = Path(args.output) if args.output else Path(cfg.paths.results_dir) / "submission.csv"
    batch_size = args.batch_size or cfg.training.studies_per_batch

    series_df = load_series_table(series_csv, cfg)
    full_adapter_map = apply_adapter_map(series_df, adapter_map, valid_adapter_keys=set(model.adapter_keys))
    sample_submission = pd.read_csv(sample_submission_path)
    study_col = cfg.labels.study_col

    # cfg.paths.raw_dir/dicom_root drive StudyDataset's DICOM lookup -- point
    # them at the test set's dir/folder for this run without mutating the
    # checkpoint's stored training config. Using the training dicom_root here
    # would silently match zero test studies (see --dicom-root help above).
    cfg = OmegaConf.merge(cfg, OmegaConf.create({"paths": {"raw_dir": str(test_dir), "dicom_root": dicom_root}}))

    study_ids = sample_submission[study_col].tolist()
    ds = StudyDataset(cfg, study_ids, labels_df=None, adapter_key_for_view_key=full_adapter_map, series_df=series_df)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_studies)

    log.info("Running inference on %d studies (batch_size=%d, device=%s)", len(ds), batch_size, device)
    t_start = time.time()
    result_study_ids, probs, latencies = run_inference(model, dl, labels, device)
    wall_clock = time.time() - t_start

    pred_df = pd.DataFrame(probs, columns=labels)
    pred_df.insert(0, study_col, result_study_ids)

    # Reindex to the sample_submission's exact study order/columns; any study
    # StudyDataset silently dropped (no series in test_series.csv at all) gets
    # the sample_submission's neutral default rather than a missing row --
    # a submission with missing rows scores zero on Kaggle, a slightly-off
    # prediction does not.
    submission = sample_submission[[study_col]].merge(pred_df, on=study_col, how="left")
    missing_mask = submission[labels[0]].isna()
    if missing_mask.any():
        log.warning(
            "%d/%d studies had no usable series -- falling back to sample_submission defaults for them",
            int(missing_mask.sum()), len(submission),
        )
        default_lookup = sample_submission.set_index(study_col)[labels]
        missing_study_ids = submission.loc[missing_mask, study_col].values
        submission.loc[missing_mask, labels] = default_lookup.loc[missing_study_ids].values

    submission = submission[[study_col] + labels]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    # latencies cover the model forward only; wall_clock also includes DICOM
    # decode/preprocessing, which is what the Efficiency Track actually times.
    mean_latency = sum(latencies) / len(latencies) if latencies else float("nan")
    log.info(
        "Wrote %s | %d rows | model-only latency %.3fs/study | end-to-end %.1fs (%.3fs/study incl. DICOM decode)",
        output_path, len(submission), mean_latency, wall_clock, wall_clock / max(len(ds), 1),
    )


if __name__ == "__main__":
    main()
