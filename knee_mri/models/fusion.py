"""KneeMRIModel: slice -> series -> view-type -> per-group study embedding -> logits.

Efficiency-track requirement drives the forward-pass shape: rather than one
backbone call per study per series, every slice across the WHOLE BATCH is
grouped by adapter_key (the LoRA/attention-query group it belongs to) and run
through the backbone in one call per adapter_key. This is the batched
(S, C, H, W) reshape the spec calls for, extended across studies since LoRA
weights (not just pooling) differ per adapter_key.
"""
import torch
import torch.nn as nn

from knee_mri.models.attention_pool import AttentionPool
from knee_mri.models.backbone import LoRABackbone
from knee_mri.models.heads import GroupHead
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


class KneeMRIModel(nn.Module):
    def __init__(self, cfg, adapter_keys, label_groups):
        """
        adapter_keys: list[str], the LoRA/attention-query vocabulary (from
            view_routing.resolve_adapter_groups; includes "other").
        label_groups: dict[group_name -> list[label_name]], defines head outputs.
        """
        super().__init__()
        self.cfg = cfg
        self.adapter_keys = list(adapter_keys)
        self.label_groups = {g: list(labels) for g, labels in label_groups.items()}
        d = cfg.backbone.hidden_dim

        self.backbone = LoRABackbone(cfg, self.adapter_keys)
        # Reused for both slice->series and series->view-type pooling within
        # an adapter_key -- both stages share the same "what matters for this
        # view type" query, and reuse keeps the param count down.
        self.view_queries = nn.ModuleDict({k: AttentionPool(d) for k in self.adapter_keys})
        self.group_queries = nn.ModuleDict({g: AttentionPool(d) for g in self.label_groups})
        self.heads = nn.ModuleDict({g: GroupHead(d, len(labels)) for g, labels in self.label_groups.items()})
        # Fallback for the rare study where every series failed to decode --
        # a submission must emit *some* prediction rather than crash.
        self.empty_study_embedding = nn.Parameter(torch.zeros(d))

        self._log_param_budget()

    def _log_param_budget(self):
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        budget = self.cfg.param_budget.max_trainable_params
        log.info("KneeMRIModel: %d trainable params (budget: %d)", n_trainable, budget)
        if n_trainable > budget:
            raise RuntimeError(
                f"Trainable param count {n_trainable} exceeds param_budget.max_trainable_params "
                f"({budget}) in configs/base.yaml -- reduce LoRA rank, adapter count, or head size."
            )

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_params(self):
        return sum(p.numel() for p in self.trainable_params())

    def trainable_state_dict(self):
        """Only LoRA + attention-query + head weights -- the frozen backbone
        (the vast majority of the parameter count) is re-downloaded from the
        HF hub at load time instead of duplicated into every checkpoint. This
        is what keeps checkpoint size aligned with the Efficiency Track.
        """
        full = self.state_dict()
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in full.items() if k in trainable_names}

    def load_trainable_state_dict(self, state_dict):
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        frozen_names = {n for n, p in self.named_parameters() if not p.requires_grad}
        unexpected_missing = [m for m in missing if m not in frozen_names]
        if unexpected_missing:
            raise RuntimeError(f"Checkpoint is missing trainable params: {unexpected_missing}")
        if unexpected:
            raise RuntimeError(f"Checkpoint has unexpected keys: {unexpected}")

    def forward(self, batch):
        """batch: list[dict] as produced by dataset.collate_studies.
        Returns dict[group_name] -> Tensor(B, n_labels_in_group) logits.
        """
        device = self.empty_study_embedding.device

        # ---- 1. Flatten every slice tensor across the batch, grouped by adapter_key.
        # flat[adapter_key] = list of (study_idx, series_idx, tensor(n_slices,3,H,W))
        flat = {k: [] for k in self.adapter_keys}
        for study_idx, item in enumerate(batch):
            for adapter_key, series_list in item["views"].items():
                for series_idx, t in enumerate(series_list):
                    flat[adapter_key].append((study_idx, series_idx, t))

        # study_idx -> adapter_key -> list[series embedding tensors (d,)], filled in as each
        # adapter_key's backbone pass completes.
        per_study_view_series = [
            {k: [None] * len(item["views"].get(k, [])) for k in item["views"]} for item in batch
        ]

        for adapter_key, entries in flat.items():
            if not entries:
                continue
            sizes = [t.shape[0] for _, _, t in entries]
            big = torch.cat([t for _, _, t in entries], dim=0).to(device)
            slice_emb = self.backbone.encode(big, adapter_key)  # (sum(sizes), d)
            splits = torch.split(slice_emb, sizes, dim=0)
            for (study_idx, series_idx, _), series_slice_emb in zip(entries, splits):
                series_emb = self.view_queries[adapter_key].pool_list(series_slice_emb)  # (d,)
                per_study_view_series[study_idx][adapter_key][series_idx] = series_emb

        # ---- 2. series -> view-type embedding (pool multiple series sharing an adapter_key).
        per_study_view_embeddings = []
        for study_views in per_study_view_series:
            view_embs = {}
            for adapter_key, series_embs in study_views.items():
                view_embs[adapter_key] = self.view_queries[adapter_key].pool_list(series_embs)
            per_study_view_embeddings.append(view_embs)

        # ---- 3. view-type -> per-group study embedding, masking to only present views.
        group_logits = {g: [] for g in self.label_groups}
        for view_embs in per_study_view_embeddings:
            if not view_embs:
                study_repr_default = self.empty_study_embedding
                for g in self.label_groups:
                    group_logits[g].append(self.heads[g](study_repr_default))
                continue
            V = torch.stack(list(view_embs.values()), dim=0)  # (K, d)
            for g, query in self.group_queries.items():
                v_group = query.pool_list(V)  # (d,)
                group_logits[g].append(self.heads[g](v_group))

        return {g: torch.stack(logits, dim=0) for g, logits in group_logits.items()}

    def flat_logits(self, group_logits, label_order):
        """Concat per-group logits back into (B, 12) in the canonical label
        order (matches utils.config.label_names)."""
        by_label = {}
        for g, labels in self.label_groups.items():
            for i, lbl in enumerate(labels):
                by_label[lbl] = group_logits[g][:, i]
        return torch.stack([by_label[lbl] for lbl in label_order], dim=1)
