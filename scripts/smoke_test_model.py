"""Pipeline-correctness smoke test: generates a small synthetic dataset (if
missing), builds the full data + model + loss stack, and runs a short overfit
loop on a tiny subset to confirm the pipeline can actually learn something
before scaling up to real data / a full training run.

Meant to run on a GPU node via slurm/smoke_test.slurm -- a full forward+
backward pass across ~10 view-key adapters is memory-heavy enough that it
OOMs the small (8GB) interactive dev allocation on this cluster.

Usage: python scripts/smoke_test_model.py [--config configs/base.yaml]
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from knee_mri.data.dataset import StudyDataset, collate_studies
from knee_mri.data.synthetic import generate_synthetic_dataset
from knee_mri.data.view_routing import load_series_table, resolve_adapter_groups
from knee_mri.losses import MultiLabelFocalLoss, compute_label_alphas
from knee_mri.models.fusion import KneeMRIModel
from knee_mri.utils.config import DEFAULT_CONFIG_PATH, label_groups, label_names, load_config_with_overrides
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--n-studies", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config_with_overrides(args.config)
    synthetic_dir = Path(cfg.paths.synthetic_dir) / "smoke_test"
    train_csv = synthetic_dir / "train.csv"
    if train_csv.exists() and not set(label_names(cfg)) <= set(pd.read_csv(train_csv, nrows=0).columns):
        # A fixture generated under an older label schema (e.g. underscore names)
        # would fail compute_label_alphas -- it's a generated fixture, rebuild it.
        log.info("Synthetic fixture at %s predates the current label names -- regenerating", synthetic_dir)
        shutil.rmtree(synthetic_dir)
    if not train_csv.exists():
        log.info("No synthetic data at %s -- generating %d studies", synthetic_dir, args.n_studies)
        generate_synthetic_dataset(synthetic_dir, n_studies=args.n_studies, n_gold_labeled=args.n_studies)
    else:
        log.info("Reusing existing synthetic data at %s", synthetic_dir)

    cfg = load_config_with_overrides(args.config, [f"paths.raw_dir={synthetic_dir}"])

    series_df = load_series_table(synthetic_dir / "train_series.csv", cfg)
    train_df = pd.read_csv(synthetic_dir / "train.csv")
    study_ids = series_df["study_id"].unique().tolist()

    adapter_map, freq = resolve_adapter_groups(series_df, cfg)
    adapter_keys = sorted(set(adapter_map.values()))

    ds = StudyDataset(cfg, study_ids, labels_df=train_df, adapter_key_for_view_key=adapter_map, series_df=series_df)
    dl = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_studies, shuffle=False)
    batch = next(iter(dl))
    log.info("Overfitting on a single fixed batch of %d studies (out of %d total)", len(batch), len(ds))

    groups = label_groups(cfg)
    labels = label_names(cfg)
    model = KneeMRIModel(cfg, adapter_keys, groups).to(args.device)

    alphas = compute_label_alphas(train_df, labels)
    criterion = MultiLabelFocalLoss(labels, alphas, cfg.loss.focal_gamma, cfg.loss.weak_label_weight)

    targets = torch.stack([item["targets"] for item in batch]).to(args.device)
    label_sources = [item["label_sources"] for item in batch]

    optimizer = torch.optim.AdamW(model.trainable_params(), lr=args.lr)

    log.info("Running %d overfit steps...", args.steps)
    losses = []
    for step in range(args.steps):
        # Move per-item slice tensors to device inside the batch dicts.
        device_batch = [
            {
                **item,
                "views": {k: [t.to(args.device) for t in v] for k, v in item["views"].items()},
            }
            for item in batch
        ]
        optimizer.zero_grad()
        out = model(device_batch)
        flat_logits = model.flat_logits(out, labels)
        loss, per_label_loss = criterion(flat_logits, targets, label_sources)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 10 == 0 or step == args.steps - 1:
            log.info("step %3d | loss %.4f", step, loss.item())

    log.info("First loss: %.4f, last loss: %.4f", losses[0], losses[-1])
    assert losses[-1] < losses[0], "Loss did not decrease during overfit test -- pipeline is not learning."
    log.info("PASS: loss decreased monotonically enough to confirm the pipeline learns.")


if __name__ == "__main__":
    main()
