"""Regression tests for two subtle multi-adapter gradient bugs in LoRABackbone.

1. peft's set_adapter() sets requires_grad=False on every adapter but the one
   just activated, and once requires_grad is False at the moment backward()
   runs, PyTorch does not populate .grad for it. Without
   LoRABackbone._reenable_all_lora_grad(), only the last-activated adapter in
   a forward() call ever received a gradient.
2. Gradient checkpointing recomputes activations during backward(). HF's
   per-layer checkpointing did that recompute with whichever adapter was
   active at backward time (the last one), so every earlier adapter got
   numerically WRONG gradients -- nonzero, so check (1) alone never caught it.
   The gradients must match a non-checkpointed run exactly.

See docs/ARCHITECTURE.md for the full writeup.

Needs facebook/dinov2-small in the HF cache (downloads it on first run if
online) but is otherwise fast -- a few seconds on CPU.
"""
import torch

from knee_mri.models.backbone import LoRABackbone
from knee_mri.utils.config import DEFAULT_CONFIG_PATH, load_config_with_overrides

ADAPTERS = ("view_a", "view_b", "view_c")


def _backbone(gradient_checkpointing):
    cfg = load_config_with_overrides(
        str(DEFAULT_CONFIG_PATH), [f"backbone.gradient_checkpointing={str(gradient_checkpointing).lower()}"]
    )
    return LoRABackbone(cfg, list(ADAPTERS))


def _grads(bb, inputs):
    bb.train()
    bb.zero_grad(set_to_none=True)
    embs = [bb.encode(x, key) for key, x in zip(ADAPTERS, inputs)]
    sum(e.pow(2).sum() for e in embs).backward()
    return {n: p.grad for n, p in bb.named_parameters() if "lora_" in n}


def test_checkpointed_multi_adapter_grads_match_non_checkpointed():
    torch.manual_seed(0)
    ref = _backbone(gradient_checkpointing=False)
    # peft zero-inits lora_B, which makes every adapter identical and lora_A's
    # grad zero -- randomize so a wrong-adapter recompute actually shows up.
    with torch.no_grad():
        for n, p in ref.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    ckpt = _backbone(gradient_checkpointing=True)
    ckpt.load_state_dict(ref.state_dict())

    inputs = [torch.randn(2, 3, 112, 112) for _ in ADAPTERS]
    g_ref, g_ckpt = _grads(ref, inputs), _grads(ckpt, inputs)

    for adapter in ADAPTERS:
        names = [n for n in g_ref if f".{adapter}." in n]
        assert names, f"no LoRA params found for adapter '{adapter}'"
        for n in names:
            assert g_ref[n] is not None and g_ckpt[n] is not None, f"{n} got no gradient"
            assert g_ref[n].abs().sum().item() > 0, f"{n} got an all-zero gradient"
            torch.testing.assert_close(g_ckpt[n], g_ref[n], rtol=1e-4, atol=1e-6, msg=f"{n}: checkpointed grad differs")


def test_every_adapter_is_trainable_at_construction():
    # train.py builds the optimizer from the params trainable right after
    # construction; peft's add_adapter() leaves every adapter but the first
    # frozen, so they silently never entered the optimizer.
    bb = _backbone(gradient_checkpointing=False)
    for adapter in ADAPTERS:
        params = [p for n, p in bb.named_parameters() if f".{adapter}." in n and "lora_" in n]
        assert params and all(p.requires_grad for p in params), f"adapter '{adapter}' not trainable at construction"
