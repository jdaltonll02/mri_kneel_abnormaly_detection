"""Training entrypoint. Stratified split -> train loop with grad accumulation
+ AMP -> per-epoch validation (AUC + latency) -> checkpoint best trainable
state -> wandb logging throughout.

Usage: python -m knee_mri.train --config configs/base.yaml [--override key=value ...]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from knee_mri.data.dataset import StudyDataset, collate_studies
from knee_mri.data.view_routing import load_series_table, resolve_adapter_groups
from knee_mri.eval import evaluate
from knee_mri.losses import MultiLabelFocalLoss, compute_label_alphas
from knee_mri.models.fusion import KneeMRIModel
from knee_mri.utils.batch import move_batch_to_device
from knee_mri.utils.config import DEFAULT_CONFIG_PATH, label_groups, label_names, load_config_with_overrides
from knee_mri.utils.logging import WandbRun, get_logger
from knee_mri.utils.plotting import plot_per_label_auc_bar, plot_per_label_auc_history, plot_training_curves

log = get_logger(__name__)


def build_splits(train_df, cfg, labels):
    study_col = cfg.labels.study_col
    Y = train_df[labels].fillna(0).values
    mskf = MultilabelStratifiedKFold(n_splits=cfg.training.n_folds, shuffle=True, random_state=cfg.seed)
    folds = list(mskf.split(train_df[study_col].values, Y))
    train_idx, val_idx = folds[cfg.training.val_fold]
    return train_df.iloc[train_idx][study_col].tolist(), train_df.iloc[val_idx][study_col].tolist()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--override", action="append", default=[], help="key.path=value dotlist overrides")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config_with_overrides(args.config, args.override)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    raw_dir = Path(cfg.paths.raw_dir)
    series_df = load_series_table(raw_dir / cfg.paths.train_series_csv, cfg)
    train_df = pd.read_csv(raw_dir / cfg.paths.train_csv)

    labels = label_names(cfg)
    groups = label_groups(cfg)

    train_studies, val_studies = build_splits(train_df, cfg, labels)
    log.info(
        "Split: %d train / %d val studies (fold %d/%d, seed %d)",
        len(train_studies), len(val_studies), cfg.training.val_fold, cfg.training.n_folds, cfg.seed,
    )

    # Fit the adapter vocabulary once on the full series table so train/val
    # (and later inference) share an identical adapter_key -> LoRA/query mapping.
    adapter_map, freq = resolve_adapter_groups(series_df, cfg)
    adapter_keys = sorted(set(adapter_map.values()))

    train_ds = StudyDataset(cfg, train_studies, labels_df=train_df, adapter_key_for_view_key=adapter_map, series_df=series_df)
    val_ds = StudyDataset(cfg, val_studies, labels_df=train_df, adapter_key_for_view_key=adapter_map, series_df=series_df)

    train_dl = DataLoader(
        train_ds, batch_size=cfg.training.studies_per_batch, shuffle=True,
        collate_fn=collate_studies, num_workers=cfg.training.num_workers,
    )
    val_dl = DataLoader(
        val_ds, batch_size=cfg.training.studies_per_batch, shuffle=False,
        collate_fn=collate_studies, num_workers=cfg.training.num_workers,
    )

    model = KneeMRIModel(cfg, adapter_keys, groups).to(device)

    alphas = compute_label_alphas(train_df, labels)
    criterion = MultiLabelFocalLoss(labels, alphas, cfg.loss.focal_gamma, cfg.loss.weak_label_weight)

    optimizer = torch.optim.AdamW(model.trainable_params(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    steps_per_epoch = max(1, len(train_dl) // cfg.training.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.training.max_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.training.warmup_steps, total_steps)
    amp_enabled = cfg.training.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    checkpoint_dir = Path(cfg.paths.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_macro_auc = -1.0
    best_epoch_metrics = None
    epochs_without_improvement = 0
    global_step = 0
    history = []  # one dict per epoch -- written to results_dir/metrics_history.json every epoch,
    # so a job killed mid-run (e.g. SLURM time limit) still leaves metrics/plots usable for analysis.

    def save_history_and_plots():
        with open(results_dir / "metrics_history.json", "w") as f:
            json.dump(history, f, indent=2)
        if len(history) >= 2:
            plot_training_curves(history, results_dir)
            plot_per_label_auc_history(history, labels, results_dir)
        if best_epoch_metrics is not None:
            plot_per_label_auc_bar(best_epoch_metrics["per_label_auc"], results_dir)

    with WandbRun(
        cfg, job_type="train", run_name=args.run_name,
        extra_config={
            "n_trainable_params": model.num_trainable_params(),
            "adapter_keys": adapter_keys,
            "view_key_frequency": freq,
        },
    ) as run:
        for epoch in range(cfg.training.max_epochs):
            model.train()
            optimizer.zero_grad()
            running_loss, n_micro = 0.0, 0
            epoch_loss_sum, epoch_loss_n = 0.0, 0

            for micro_step, batch in enumerate(train_dl):
                device_batch = move_batch_to_device(batch, device)
                targets = torch.stack([item["targets"] for item in batch]).to(device)
                label_sources = [item["label_sources"] for item in batch]

                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = model(device_batch)
                    flat_logits = model.flat_logits(out, labels)
                    loss, _ = criterion(flat_logits, targets, label_sources)
                    loss_scaled = loss / cfg.training.grad_accum_steps

                scaler.scale(loss_scaled).backward()
                running_loss += loss.item()
                n_micro += 1
                epoch_loss_sum += loss.item()
                epoch_loss_n += 1

                is_last_batch_of_epoch = micro_step == len(train_dl) - 1
                if (micro_step + 1) % cfg.training.grad_accum_steps == 0 or is_last_batch_of_epoch:
                    # The `or is_last_batch_of_epoch` flushes a partial accumulation
                    # cycle at each epoch boundary -- without it, gradients from a
                    # trailing partial cycle are silently wiped by the next epoch's
                    # zero_grad() before ever being applied.
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.trainable_params(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    run.log(
                        {"train/loss": running_loss / n_micro, "train/lr": scheduler.get_last_lr()[0]},
                        step=global_step,
                    )
                    running_loss, n_micro = 0.0, 0

            train_loss_epoch = epoch_loss_sum / epoch_loss_n if epoch_loss_n else float("nan")
            val_metrics = evaluate(model, val_dl, labels, device)
            log.info(
                "epoch %d | train_loss=%.4f | val macro_auc=%.4f | latency=%.3fs/study",
                epoch, train_loss_epoch, val_metrics["macro_auc"], val_metrics["mean_latency_sec_per_study"],
            )
            run.log(
                {
                    "val/macro_auc": val_metrics["macro_auc"],
                    "val/latency_sec_per_study": val_metrics["mean_latency_sec_per_study"],
                    **{f"val/auc_{lbl}": v for lbl, v in val_metrics["per_label_auc"].items()},
                    "epoch": epoch,
                },
                step=global_step,
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss_epoch,
                    "val_macro_auc": val_metrics["macro_auc"],
                    "val_latency_sec_per_study": val_metrics["mean_latency_sec_per_study"],
                    "per_label_auc": val_metrics["per_label_auc"],
                }
            )

            if val_metrics["macro_auc"] > best_macro_auc:
                best_macro_auc = val_metrics["macro_auc"]
                best_epoch_metrics = history[-1]
                epochs_without_improvement = 0
                ckpt_path = checkpoint_dir / "best.pt"
                tmp_path = checkpoint_dir / f"best.pt.tmp-{global_step}"
                torch.save(
                    {
                        "trainable_state_dict": model.trainable_state_dict(),
                        "adapter_keys": adapter_keys,
                        "adapter_map": adapter_map,
                        "label_groups": groups,
                        "epoch": epoch,
                        "val_macro_auc": best_macro_auc,
                        "per_label_auc": val_metrics["per_label_auc"],
                        "cfg": OmegaConf.to_container(cfg, resolve=True),
                    },
                    tmp_path,
                )
                # Atomic rename -- a concurrent reader (e.g. an eval job polling
                # the latest checkpoint) always sees either the old complete
                # file or the new one, never a partially-written torch.save.
                tmp_path.replace(ckpt_path)
                log.info("New best macro_auc=%.4f -- saved %s", best_macro_auc, ckpt_path)
            else:
                epochs_without_improvement += 1

            save_history_and_plots()

            if epochs_without_improvement >= cfg.training.early_stop_patience:
                log.info(
                    "Early stopping at epoch %d (%d epochs without improvement)",
                    epoch, epochs_without_improvement,
                )
                break

        run.summary_update(
            {"best_val_macro_auc": best_macro_auc, "n_trainable_params": model.num_trainable_params()}
        )

    with open(results_dir / "train_summary.json", "w") as f:
        json.dump(
            {
                "best_val_macro_auc": best_macro_auc,
                "best_epoch": best_epoch_metrics["epoch"] if best_epoch_metrics else None,
                "best_per_label_auc": best_epoch_metrics["per_label_auc"] if best_epoch_metrics else None,
                "n_trainable_params": model.num_trainable_params(),
                "n_epochs_run": len(history),
                "checkpoint_path": str(checkpoint_dir / "best.pt"),
            },
            f, indent=2,
        )
    log.info("Wrote metrics_history.json, training_curves.png, per_label_auc_*.png, train_summary.json to %s", results_dir)


if __name__ == "__main__":
    main()
