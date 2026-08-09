"""Per-label focal loss with base-rate-derived alpha and gold/weak sample weighting.

Base rates vary wildly across the 12 labels (Fracture and Bakers_Cyst are rare,
ACL/meniscus less so) so alpha is computed per label from the training data
rather than a single global value. Weak-labeled (study, label) pairs get an
explicit down-weight relative to gold pairs; "missing" pairs (no gold label,
no validated weak label for that condition) get weight 0 -- they never
contribute gradient rather than being imputed as negative.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


def compute_label_alphas(train_df, labels, eps=1e-3):
    """alpha_t (weight on the POSITIVE class) per label = 1 - base_rate, so
    rarer positives get more weight. Computed only from rows with a non-null
    value for that label (a study missing one label can still count for others).
    """
    alphas = {}
    for lbl in labels:
        if lbl not in train_df.columns:
            raise ValueError(f"Label '{lbl}' not found in train.csv columns: {list(train_df.columns)}")
        valid = train_df[lbl].dropna()
        if len(valid) == 0:
            log.warning("Label '%s' has zero labeled rows -- defaulting alpha=0.5", lbl)
            alphas[lbl] = 0.5
            continue
        base_rate = float(valid.mean())
        base_rate = min(max(base_rate, eps), 1 - eps)
        alphas[lbl] = 1.0 - base_rate
    log.info("Per-label focal alpha (base-rate derived): %s", alphas)
    return alphas


def _focal_loss_elementwise(logits, targets, alpha, gamma):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * (1 - p_t).pow(gamma) * ce


class MultiLabelFocalLoss(nn.Module):
    def __init__(self, labels, alphas, gamma, weak_label_weight):
        super().__init__()
        self.labels = list(labels)
        self.gamma = gamma
        self.weak_label_weight = weak_label_weight
        self.register_buffer("alpha", torch.tensor([alphas[lbl] for lbl in self.labels], dtype=torch.float32))

    def sample_weights(self, label_sources_batch):
        """label_sources_batch: list[list[str]], outer=batch, inner=per-label
        source string ('gold' | 'weak' | 'uncertain' | 'missing').
        Returns (B, n_labels) float tensor.
        """
        weights = torch.zeros(len(label_sources_batch), len(self.labels))
        for i, sources in enumerate(label_sources_batch):
            for j, src in enumerate(sources):
                if src == "gold":
                    weights[i, j] = 1.0
                elif src == "weak":
                    weights[i, j] = self.weak_label_weight
                # "missing" / "uncertain" stay at 0.0 -- no gradient contribution.
        return weights

    def forward(self, logits, targets, label_sources_batch):
        """logits, targets: (B, n_labels). Returns (scalar_loss, per_label_loss (n_labels,))."""
        weights = self.sample_weights(label_sources_batch).to(logits.device)
        elementwise = _focal_loss_elementwise(logits, targets, self.alpha.to(logits.device), self.gamma)
        weighted = elementwise * weights

        per_label_weight_sum = weights.sum(dim=0).clamp_min(1e-8)
        per_label_loss = weighted.sum(dim=0) / per_label_weight_sum

        total_weight = weights.sum().clamp_min(1e-8)
        scalar_loss = weighted.sum() / total_weight
        return scalar_loss, per_label_loss.detach()
