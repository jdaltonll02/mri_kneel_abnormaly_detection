"""Regression test for a subtle peft interaction: set_adapter() sets
requires_grad=False on every adapter but the one just activated, and once
requires_grad is False at the moment backward() runs, PyTorch does not
populate .grad for it -- even for ops recorded earlier in the same forward()
while that parameter was still requires_grad=True. Without
LoRABackbone._reenable_all_lora_grad(), only the last-activated adapter in a
forward() call ever received a gradient; the other adapters silently never
trained. See docs/ARCHITECTURE.md for the full writeup.

Needs network access (downloads facebook/dinov2-small from the HF hub on
first run) but is otherwise fast -- a couple of seconds on CPU.
"""
import torch

from knee_mri.models.backbone import LoRABackbone
from knee_mri.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_all_active_adapters_in_a_forward_pass_receive_gradients():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    bb = LoRABackbone(cfg, ["view_a", "view_b", "view_c"])

    x_a = torch.randn(2, 3, 224, 224)
    x_b = torch.randn(2, 3, 224, 224)
    x_c = torch.randn(2, 3, 224, 224)

    emb_a = bb.encode(x_a, "view_a")
    emb_b = bb.encode(x_b, "view_b")
    emb_c = bb.encode(x_c, "view_c")  # activated last -- would be the only one to get grad without the fix

    (emb_a.sum() + emb_b.sum() + emb_c.sum()).backward()

    named = dict(bb.named_parameters())
    for adapter in ("view_a", "view_b", "view_c"):
        lora_b = named[f"model.base_model.model.embeddings.patch_embeddings.projection.lora_B.{adapter}.weight"]
        assert lora_b.grad is not None, f"adapter '{adapter}' got no gradient at all"
        assert lora_b.grad.abs().sum().item() > 0, f"adapter '{adapter}' got an all-zero gradient"
