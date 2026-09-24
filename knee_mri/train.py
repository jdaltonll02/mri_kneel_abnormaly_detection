"""Training entrypoint. Stratified split -> train loop with grad accumulation
+ AMP -> per-epoch validation (AUC + latency) -> checkpoint best trainable
state -> wandb logging throughout.

Usage (single GPU): python -m knee_mri.train --config configs/base.yaml [--override key=value ...]
Usage (multi GPU):  torchrun --standalone --nproc_per_node=N -m knee_mri.train ...

Multi-GPU uses DistributedDataParallel with find_unused_parameters=True --
required because which LoRA adapters actually get exercised in a given batch
varies (see docs/ARCHITECTURE.md's adapter-routing section), so DDP can't
assume every parameter gets a gradient every step. Only rank 0 evaluates
(against the full, non-sharded val set -- avoids cross-rank AUC aggregation
for what's a small fraction of epoch time), logs to wandb, and writes
checkpoints/metrics/plots; other ranks wait at a barrier and receive the
early-stop decision via broadcast so every rank breaks the loop together.
Gradient sync happens on every backward() call (including mid-accumulation
micro-steps), not just at the optimizer-step boundary -- correct, but
`model.no_sync()` around the non-final micro-steps of each accumulation
cycle would cut redundant all-reduces if this ever becomes a bottleneck.
"""
import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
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


def studies_with_labels(labels_df, labels, study_col, source="any"):
    """Study IDs with at least one usable label. source="gold" counts only gold
    labels (a {lbl}__source column, if present, must say "gold"; plain
    train.csv values are implicitly gold)."""
    has = []
    for lbl in labels:
        present = labels_df[lbl].notna()
        src_col = f"{lbl}__source"
        if source == "gold" and src_col in labels_df.columns:
            present &= labels_df[src_col] == "gold"
        has.append(present)
    mask = pd.concat(has, axis=1).any(axis=1)
    return set(labels_df.loc[mask, study_col])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--override", action="append", default=[], help="key.path=value dotlist overrides")
    parser.add_argument(
        "--run-name", default=None,
        help="Also names this run's checkpoint/results subdir. Defaults to fold<k>-<SLURM_JOB_ID> (stable "
        "across a SLURM requeue, so a preempted job resumes from its own last.pt) or fold<k>-<timestamp>.",
    )
    return parser.parse_args()


def default_run_tag(cfg):
    job = os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d-%H%M%S")
    return f"fold{cfg.training.val_fold}-{job}"


def main():
    args = parse_args()
    cfg = load_config_with_overrides(args.config, args.override)

    # torchrun sets WORLD_SIZE/RANK/LOCAL_RANK; plain `python -m knee_mri.train`
    # leaves them unset, so this is a no-op single-process path unless launched
    # via torchrun.
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1
    if distributed:
        # Non-main ranks sit in a collective while rank 0 alone runs the full
        # validation pass (DICOM decode of every val study) -- NCCL's 10-minute
        # default timeout would kill the job on the real dataset.
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank = 0, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    if is_main:
        log.info("Device: %s (world_size=%d, distributed=%s)", device, world_size, distributed)

    raw_dir = Path(cfg.paths.raw_dir)
    series_df = load_series_table(raw_dir / cfg.paths.train_series_csv, cfg)
    train_df = pd.read_csv(raw_dir / cfg.paths.train_csv)

    labels = label_names(cfg)
    groups = label_groups(cfg)

    # Deterministic given the same cfg.seed/inputs -- every rank computes an
    # identical split/adapter vocabulary independently, no broadcast needed.
    train_studies, val_studies = build_splits(train_df, cfg, labels)
    # Only 58/4407 studies in the real train.csv have gold labels. A study with
    # no usable label gets zero loss weight but still costs a full backbone
    # forward+backward (a 28-min epoch that only ~45 studies learned from), and
    # contributes nothing to validation -- drop those from both splits.
    labeled = studies_with_labels(train_df, labels, cfg.labels.study_col)
    n_gold_val = len(studies_with_labels(train_df, labels, cfg.labels.study_col, source="gold") & set(val_studies))
    train_studies = [s for s in train_studies if s in labeled]
    val_studies = [s for s in val_studies if s in labeled]
    if is_main:
        log.info(
            "Split: %d train / %d val studies with >=1 usable label (%d val studies with gold labels; "
            "fold %d/%d, seed %d)",
            len(train_studies), len(val_studies), n_gold_val, cfg.training.val_fold, cfg.training.n_folds, cfg.seed,
        )

    adapter_map, freq = resolve_adapter_groups(series_df, cfg)
    adapter_keys = sorted(set(adapter_map.values()))

    # Preprocessed slices from /data (scripts/build_slice_cache.py) rather than
    # decoding DICOMs every epoch; select() keeps older configs working.
    slice_cache_dir = cfg.paths.slice_cache_dir if OmegaConf.select(cfg, "training.use_slice_cache", default=False) else None
    train_ds = StudyDataset(cfg, train_studies, labels_df=train_df, adapter_key_for_view_key=adapter_map,
                            series_df=series_df, slice_cache_dir=slice_cache_dir)

    if distributed:
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed)
        train_dl = DataLoader(
            train_ds, batch_size=cfg.training.studies_per_batch, sampler=train_sampler,
            collate_fn=collate_studies, num_workers=cfg.training.num_workers,
        )
    else:
        train_sampler = None
        train_dl = DataLoader(
            train_ds, batch_size=cfg.training.studies_per_batch, shuffle=True,
            collate_fn=collate_studies, num_workers=cfg.training.num_workers,
        )

    # Validation only ever runs on rank 0, against the full (non-sharded) val
    # set -- see module docstring for why.
    val_dl = None
    if is_main:
        val_ds = StudyDataset(cfg, val_studies, labels_df=train_df, adapter_key_for_view_key=adapter_map,
                              series_df=series_df, slice_cache_dir=slice_cache_dir)
        val_dl = DataLoader(
            val_ds, batch_size=cfg.training.studies_per_batch, shuffle=False,
            collate_fn=collate_studies, num_workers=cfg.training.num_workers,
        )

    model = KneeMRIModel(cfg, adapter_keys, groups).to(device)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    # Custom methods (trainable_params, flat_logits, checkpoint (de)serialization)
    # live on the underlying module -- DDP only forwards forward(). Always use
    # raw_model for those; use `model(...)` (the possibly-wrapped object) for
    # the actual forward pass so DDP's gradient-sync hooks fire.
    raw_model = model.module if distributed else model

    alphas = compute_label_alphas(train_df, labels)
    criterion = MultiLabelFocalLoss(labels, alphas, cfg.loss.focal_gamma, cfg.loss.weak_label_weight)

    optimizer = torch.optim.AdamW(raw_model.trainable_params(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    # ceil, not floor: the end-of-epoch flush below makes a partial
    # accumulation cycle its own optimizer step.
    steps_per_epoch = max(1, math.ceil(len(train_dl) / cfg.training.grad_accum_steps))
    total_steps = steps_per_epoch * cfg.training.max_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.training.warmup_steps, total_steps)
    amp_enabled = cfg.training.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # Per-run subdirs: a shared checkpoints/best.pt was overwritten by every
    # new run/fold after its first epoch, regardless of which was better.
    run_tag = args.run_name or default_run_tag(cfg)
    checkpoint_dir = Path(cfg.paths.checkpoint_dir) / run_tag
    results_dir = Path(cfg.paths.results_dir) / run_tag
    if is_main:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

    best_macro_auc = -1.0
    best_epoch_metrics = None
    epochs_without_improvement = 0
    global_step = 0
    history = []  # one dict per epoch -- written to results_dir/metrics_history.json every epoch,
    # so a job killed mid-run (e.g. SLURM time limit) still leaves metrics/plots usable for analysis.
    start_epoch = 0

    # Resume: jobs run on the preempt partition, so a requeued job (same
    # SLURM_JOB_ID -> same run_tag) picks up from the last completed epoch.
    last_path = checkpoint_dir / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        raw_model.load_trainable_state_dict(state["trainable_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        global_step = state["global_step"]
        best_macro_auc = state["best_macro_auc"]
        epochs_without_improvement = state["epochs_without_improvement"]
        history = state["history"]
        best_epoch_metrics = next((h for h in history if h["epoch"] == state["best_epoch"]), None)
        if epochs_without_improvement >= cfg.training.early_stop_patience:
            start_epoch = cfg.training.max_epochs  # had already early-stopped before the requeue
        if is_main:
            log.info("Resuming %s from epoch %d (best macro_auc so far %.4f)", run_tag, start_epoch, best_macro_auc)

    def atomic_save(obj, path):
        # A concurrent reader (e.g. an eval job polling the checkpoint) always
        # sees either the old complete file or the new one, never a
        # partially-written torch.save.
        tmp_path = path.with_name(f"{path.name}.tmp-{global_step}")
        torch.save(obj, tmp_path)
        tmp_path.replace(path)

    def save_history_and_plots():
        with open(results_dir / "metrics_history.json", "w") as f:
            json.dump(history, f, indent=2)
        if len(history) >= 2:
            plot_training_curves(history, results_dir)
            plot_per_label_auc_history(history, labels, results_dir)
        if best_epoch_metrics is not None:
            plot_per_label_auc_bar(best_epoch_metrics["per_label_auc"], results_dir)

    run = None
    if is_main:
        run = WandbRun(
            cfg, job_type="train", run_name=run_tag,
            extra_config={
                "n_trainable_params": raw_model.num_trainable_params(),
                "adapter_keys": adapter_keys,
                "view_key_frequency": freq,
                "world_size": world_size,
            },
        )
        run.__enter__()

    try:
        for epoch in range(start_epoch, cfg.training.max_epochs):
            if distributed:
                train_sampler.set_epoch(epoch)  # re-shuffles differently per epoch across ranks
            model.train()
            optimizer.zero_grad()
            running_loss, n_micro = 0.0, 0  # n_micro = backward() calls in the current accumulation cycle
            epoch_loss_sum, epoch_loss_n = 0.0, 0

            for micro_step, batch in enumerate(train_dl):
                device_batch = move_batch_to_device(batch, device)
                targets = torch.stack([item["targets"] for item in batch]).to(device)
                label_sources = [item["label_sources"] for item in batch]

                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = model(device_batch)
                    flat_logits = raw_model.flat_logits(out, labels)
                    loss, _ = criterion(flat_logits, targets, label_sources)

                is_finite = torch.isfinite(loss)
                if distributed:
                    # A single rank hitting non-finite loss on its own local data
                    # must not skip backward() while other ranks proceed -- DDP's
                    # collective all-reduce hooks would then hang forever waiting
                    # for the skipping rank's contribution. All ranks must agree
                    # to skip (or not) together.
                    finite_flag = torch.tensor([1 if is_finite else 0], device=device)
                    dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
                    is_finite = bool(finite_flag.item())
                if not is_finite:
                    # A single malformed slice/study slipping past dicom_io's own
                    # finite-check (or any other numerical hiccup) must not corrupt
                    # the model -- skip this micro-batch's backward entirely rather
                    # than let autograd propagate NaN into every parameter's .grad.
                    log.warning(
                        "Non-finite loss at epoch %d micro_step %d (studies: %s) -- skipping this micro-batch",
                        epoch, micro_step, [item["study_id"] for item in batch],
                    )
                else:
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
                    if n_micro == 0:
                        # Every micro-batch in this cycle was skipped as non-finite,
                        # so no parameter has a gradient -- GradScaler.step() raises
                        # "No inf checks were recorded" here. n_micro is identical on
                        # every rank (the skip decision is all-reduced above), so all
                        # ranks skip together.
                        log.warning("epoch %d: whole accumulation cycle skipped (non-finite loss) -- no optimizer step", epoch)
                        optimizer.zero_grad()
                        continue
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.trainable_params(), max_norm=1.0)
                    scale_before = scaler.get_scale()
                    if not amp_enabled and not torch.isfinite(grad_norm):
                        # With AMP off, GradScaler is a pass-through and would apply
                        # NaN/Inf grads straight to the weights. grad_norm is computed
                        # from all-reduced grads, so every rank agrees.
                        log.warning("epoch %d step %d: non-finite grad_norm with AMP off -- skipping optimizer.step()", epoch, global_step)
                    else:
                        scaler.step(optimizer)
                    scaler.update()
                    if amp_enabled and scaler.get_scale() < scale_before:
                        # GradScaler detected non-finite gradients internally and
                        # skipped optimizer.step() for this update -- log it, since
                        # otherwise this happens completely silently.
                        log.warning(
                            "epoch %d step %d: GradScaler skipped optimizer.step() (non-finite gradients, "
                            "grad_norm=%s) -- scale reduced %.1f -> %.1f",
                            epoch, global_step, grad_norm.item(), scale_before, scaler.get_scale(),
                        )
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    log_loss = running_loss / n_micro if n_micro else float("nan")
                    log_grad_norm = grad_norm.item()
                    if distributed:
                        # Average across ranks so the logged curve reflects the
                        # global batch, not just rank 0's shard.
                        stats = torch.tensor([log_loss, log_grad_norm], device=device)
                        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                        log_loss, log_grad_norm = (stats / world_size).tolist()
                    if is_main:
                        run.log(
                            {"train/loss": log_loss, "train/lr": scheduler.get_last_lr()[0], "train/grad_norm": log_grad_norm},
                            step=global_step,
                        )
                    running_loss, n_micro = 0.0, 0

            if distributed:
                sum_n = torch.tensor([epoch_loss_sum, float(epoch_loss_n)], device=device)
                dist.all_reduce(sum_n, op=dist.ReduceOp.SUM)
                epoch_loss_sum, epoch_loss_n = sum_n[0].item(), sum_n[1].item()
            train_loss_epoch = epoch_loss_sum / epoch_loss_n if epoch_loss_n else float("nan")

            stop = False
            if is_main:
                val_metrics = evaluate(raw_model, val_dl, labels, device)
                log.info(
                    "epoch %d | train_loss=%.4f | val macro_auc=%.4f (gold) weak_macro_auc=%.4f | latency=%.3fs/study",
                    epoch, train_loss_epoch, val_metrics["macro_auc"], val_metrics["weak_macro_auc"],
                    val_metrics["mean_latency_sec_per_study"],
                )
                run.log(
                    {
                        "val/macro_auc": val_metrics["macro_auc"],
                        "val/latency_sec_per_study": val_metrics["mean_latency_sec_per_study"],
                        "val/weak_macro_auc": val_metrics["weak_macro_auc"],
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
                        "val_weak_macro_auc": val_metrics["weak_macro_auc"],
                        "val_latency_sec_per_study": val_metrics["mean_latency_sec_per_study"],
                        "per_label_auc": val_metrics["per_label_auc"],
                    }
                )

                if val_metrics["macro_auc"] > best_macro_auc:
                    best_macro_auc = val_metrics["macro_auc"]
                    best_epoch_metrics = history[-1]
                    epochs_without_improvement = 0
                    ckpt_path = checkpoint_dir / "best.pt"
                    atomic_save(
                        {
                            "trainable_state_dict": raw_model.trainable_state_dict(),
                            "adapter_keys": adapter_keys,
                            "adapter_map": adapter_map,
                            "label_groups": groups,
                            "epoch": epoch,
                            "val_macro_auc": best_macro_auc,
                            "per_label_auc": val_metrics["per_label_auc"],
                            "cfg": OmegaConf.to_container(cfg, resolve=True),
                        },
                        ckpt_path,
                    )
                    log.info("New best macro_auc=%.4f -- saved %s", best_macro_auc, ckpt_path)
                else:
                    epochs_without_improvement += 1

                save_history_and_plots()
                atomic_save(
                    {
                        "trainable_state_dict": raw_model.trainable_state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_macro_auc": best_macro_auc,
                        "best_epoch": best_epoch_metrics["epoch"] if best_epoch_metrics else None,
                        "epochs_without_improvement": epochs_without_improvement,
                        "history": history,
                    },
                    last_path,
                )
                stop = epochs_without_improvement >= cfg.training.early_stop_patience
                if stop:
                    log.info(
                        "Early stopping at epoch %d (%d epochs without improvement)",
                        epoch, epochs_without_improvement,
                    )

            if distributed:
                # Broadcast rank 0's stop decision so every rank breaks together --
                # otherwise non-main ranks would loop forever waiting at the next
                # epoch's collective ops that rank 0 (already past `break`) never joins.
                stop_tensor = torch.tensor([1 if stop else 0], device=device)
                dist.broadcast(stop_tensor, src=0)
                stop = bool(stop_tensor.item())
                dist.barrier()

            if stop:
                break

        if is_main:
            run.summary_update(
                {"best_val_macro_auc": best_macro_auc, "n_trainable_params": raw_model.num_trainable_params()}
            )
    finally:
        if is_main and run is not None:
            run.finish()
        if distributed:
            dist.destroy_process_group()

    if is_main:
        with open(results_dir / "train_summary.json", "w") as f:
            json.dump(
                {
                    "best_val_macro_auc": best_macro_auc,
                    "best_epoch": best_epoch_metrics["epoch"] if best_epoch_metrics else None,
                    "best_per_label_auc": best_epoch_metrics["per_label_auc"] if best_epoch_metrics else None,
                    "n_trainable_params": raw_model.num_trainable_params(),
                    "n_epochs_run": len(history),
                    "checkpoint_path": str(checkpoint_dir / "best.pt"),
                },
                f, indent=2,
            )
        log.info("Wrote metrics_history.json, training_curves.png, per_label_auc_*.png, train_summary.json to %s", results_dir)


if __name__ == "__main__":
    main()
