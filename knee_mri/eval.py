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

    per_label_auc, macro_auc = _aucs(targets, probs, sources, labels, "gold")
    # Secondary, NOT ground truth: AUC against validated weak (report-derived)
    # labels. With only ~12 gold studies per fold, the gold AUC is very noisy;
    # this one covers far more studies but inherits the weak labeler's errors.
    weak_per_label_auc, weak_macro_auc = _aucs(targets, probs, sources, labels, "weak", warn=False)

    return {
        "study_ids": study_ids,
        "targets": targets,
        "probs": probs,
        "sources": sources,
        "per_label_auc": per_label_auc,
        "macro_auc": macro_auc,
        "weak_per_label_auc": weak_per_label_auc,
        "weak_macro_auc": weak_macro_auc,
        "mean_latency_sec_per_study": float(np.mean(latencies)) if latencies else float("nan"),
    }


def _aucs(targets, probs, sources, labels, source, warn=True):
    """Per-label + macro AUC over the (study, label) pairs whose label_source == source."""
    per_label = {}
    for j, lbl in enumerate(labels):
        mask = sources[:, j] == source
        y, p = targets[mask, j], probs[mask, j]
        if mask.sum() < 2 or len(np.unique(y)) < 2:
            if warn:
                log.warning(
                    "Label '%s': only %d %s examples with %d distinct classes -- AUC undefined, skipping",
                    lbl, int(mask.sum()), source, len(np.unique(y)),
                )
            per_label[lbl] = float("nan")
            continue
        per_label[lbl] = roc_auc_score(y, p)
    valid = [v for v in per_label.values() if not np.isnan(v)]
    return per_label, (float(np.mean(valid)) if valid else float("nan"))
