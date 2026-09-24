"""Frozen 2D foundation-model slice encoder with one LoRA adapter set per
adapter_key (a view_key group from view_routing.resolve_adapter_groups, plus
the shared "other" bucket). Swappable backbone via cfg.backbone.name.

Multiple adapters live on one base model (peft's multi-adapter API) so the
base FM weights are only stored once regardless of how many view_key groups
exist -- this is what keeps the checkpoint and trainable-param count small
for the Efficiency Track.
"""
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel

from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


class LoRABackbone(nn.Module):
    def __init__(self, cfg, adapter_keys):
        """adapter_keys: list[str], the distinct LoRA adapter names to create
        (typically the view_routing adapter vocabulary, e.g.
        ["Sagittal_1_1", "Sagittal_1_0", ..., "other"]).
        """
        super().__init__()
        base_model = AutoModel.from_pretrained(cfg.backbone.name, cache_dir=cfg.paths.cache_dir)
        if cfg.backbone.freeze_base:
            for p in base_model.parameters():
                p.requires_grad_(False)
        # Gradient checkpointing is done here in encode(), NOT via HF's
        # base_model.gradient_checkpointing_enable(). HF's per-layer
        # checkpointing re-runs each layer's forward during backward(), and
        # by then set_adapter() has already moved on to the last adapter_key
        # in the batch -- so every earlier adapter's recompute silently used
        # the wrong LoRA weights (measured: 120-160% relative gradient error
        # on every adapter but the last, forward output unchanged). See
        # docs/ARCHITECTURE.md and tests/test_backbone_multi_adapter_grad.py.
        self.gradient_checkpointing = bool(cfg.backbone.gradient_checkpointing)

        lora_config = LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=list(cfg.lora.target_modules),
            bias="none",
        )

        if not adapter_keys:
            raise ValueError("adapter_keys must be non-empty")

        self.adapter_keys = list(adapter_keys)
        peft_model = get_peft_model(base_model, lora_config, adapter_name=self.adapter_keys[0])
        for key in self.adapter_keys[1:]:
            peft_model.add_adapter(key, lora_config)
        self.model = peft_model
        self.hidden_dim = cfg.backbone.hidden_dim
        self.max_encode_batch = cfg.backbone.max_encode_batch
        # add_adapter() creates every adapter after the first with
        # requires_grad=False. train.py builds AdamW from the params that are
        # trainable at construction time, so without this every adapter but
        # adapter_keys[0] was never in the optimizer at all -- it got grads
        # (see _reenable_all_lora_grad) but was never stepped, and the
        # param-budget count only included one adapter.
        self._reenable_all_lora_grad()

        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info(
            "LoRABackbone: %d adapter(s) (%s), %d trainable LoRA params",
            len(self.adapter_keys), self.adapter_keys, n_trainable,
        )

    def encode(self, pixel_values, adapter_key):
        """pixel_values: (N, 3, H, W) -> (N, hidden_dim) CLS-token embeddings.

        Chunked at max_encode_batch regardless of N: a single adapter_key can
        collect slices from many series/studies in one batch, and an
        unbounded single forward call is what OOMs even a 48GB GPU once
        gradient checkpointing alone isn't enough (see configs/base.yaml).
        """
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        chunks = []
        for i in range(0, pixel_values.shape[0], self.max_encode_batch):
            chunk = pixel_values[i : i + self.max_encode_batch]
            if use_ckpt:
                # Whole-backbone checkpoint per chunk, with set_adapter INSIDE the
                # checkpointed function: the backward-time recompute re-runs
                # _encode_chunk, which re-activates this chunk's own adapter.
                chunks.append(checkpoint(self._encode_chunk, chunk, adapter_key, use_reentrant=False))
            else:
                chunks.append(self._encode_chunk(chunk, adapter_key))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _encode_chunk(self, pixel_values, adapter_key):
        self.model.set_adapter(adapter_key)
        self._reenable_all_lora_grad()
        return self.model(pixel_values=pixel_values).last_hidden_state[:, 0, :]

    def _reenable_all_lora_grad(self):
        """peft's set_adapter() sets requires_grad=False on every OTHER adapter's
        LoRA weights as a side effect (it assumes one adapter is "in use" at a
        time). Our design activates many adapters within a single forward() call
        before one combined backward() -- confirmed empirically that without this,
        only the LAST-activated adapter in a forward() call receives any gradient
        at all; every earlier one silently gets `grad is None`. Forward-pass
        numerics are unaffected (branch selection is governed by
        `active_adapters`/set_adapter, not requires_grad -- verified separately),
        so unconditionally re-enabling every adapter's grad after each switch is
        safe and keeps all of them simultaneously trainable.
        """
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_params(self):
        return sum(p.numel() for p in self.trainable_parameters())
