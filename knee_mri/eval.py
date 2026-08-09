"""Per-label + macro AUC evaluation, plus per-study inference latency (needed
for the Efficiency Track formula). Metrics are computed only over GOLD-labeled
(study, label) pairs -- weak/uncertain/missing entries aren't ground truth and
would bias the AUC if included.
"""
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from knee_mri.utils.batch import move_batch_to_device
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


@torch.no_grad()
def evaluate(model, dataloader, labels, device):
    model.eval()
    study_ids, targets, sources, probs, latencies = [], [], [], [], []

    for batch in dataloader:
        device_batch = move_batch_to_device(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        out = model(device_batch)
        flat_logits = model.flat_logits(out, labels)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0
        batch_probs = torch.sigmoid(flat_logits).cpu().numpy()

        for i, item in enumerate(batch):
            study_ids.append(item["study_id"])
            targets.append(item["targets"].numpy())
            sources.append(item["label_sources"])
            probs.append(batch_probs[i])
            latencies.append(elapsed / len(batch))  # amortized; per-study isolation is infer.py's job

    targets = np.stack(targets)  # (N, n_labels)
    probs = np.stack(probs)      # (N, n_labels)
    sources = np.array(sources)  # (N, n_labels) of strings

    per_label_auc = {}
    for j, lbl in enumerate(labels):
        gold_mask = sources[:, j] == "gold"
        y = targets[gold_mask, j]
        p = probs[gold_mask, j]
        if gold_mask.sum() < 2 or len(np.unique(y)) < 2:
            log.warning(
                "Label '%s': only %d gold examples with %d distinct classes -- AUC undefined, skipping",
                lbl, int(gold_mask.sum()), len(np.unique(y)),
            )
            per_label_auc[lbl] = float("nan")
            continue
        per_label_auc[lbl] = roc_auc_score(y, p)

    valid_aucs = [v for v in per_label_auc.values() if not np.isnan(v)]
    macro_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")

    return {
        "study_ids": study_ids,
        "targets": targets,
        "probs": probs,
        "sources": sources,
        "per_label_auc": per_label_auc,
        "macro_auc": macro_auc,
        "mean_latency_sec_per_study": float(np.mean(latencies)) if latencies else float("nan"),
    }
