# Architecture

## Hierarchy

```
Slice (SOPInstanceUID)
  --[frozen 2D FM + LoRA, one adapter per view_key group]-->
Slice embedding
  --[attention pool, query per adapter_key]-->
Series embedding (per SeriesInstanceUID)
  --[attention pool, SAME query reused]-->
View-type embedding (per adapter_key, pooling multiple series that share a view_key group)
  --[attention pool, query per label group, masked to views present for this study]-->
Study embedding (one per label group: ligament_meniscus / oa / fluid_inflammatory / trauma)
  --[Linear -> GELU -> Linear]-->
Per-label logits
```

Code: `knee_mri/models/backbone.py` (slice encoder), `attention_pool.py` (the
reusable pooling primitive), `fusion.py` (`KneeMRIModel`, orchestrates the
whole hierarchy end to end in one `forward()`), `heads.py` (group MLPs).

## Adapter/view-key routing

`knee_mri/data/view_routing.py` builds `view_key = f"{plane}_{fluid_sensitive}_{fat_suppression}"`
per series from `train_series.csv`, then buckets view_keys into an **adapter
vocabulary**: a view_key present in at least `view_routing.min_frequency_for_own_adapter`
fraction of studies gets its own LoRA adapter + attention query; everything
else routes to a shared `"other"` bucket. This vocabulary is fit once on the
training series table and reused (persisted in the training checkpoint) for
validation and inference, so a view_key that's rare or unseen at test time
falls back to `"other"` rather than getting an untrained adapter
(`view_routing.apply_adapter_map`).

Missing views are handled by masking, not imputation: `fusion.py` only stacks
the view-type embeddings a study actually has before the group-level
attention pool, and a study with zero usable series at all falls back to a
learned `empty_study_embedding` rather than crashing.

## peft multi-adapter gotcha: `set_adapter()` silently kills gradients for every adapter but the last (critical, non-obvious)

One forward() call activates many LoRA adapters in sequence (one per
adapter_key present in the batch, via `LoRABackbone.encode()`) before a
single combined `backward()`. peft's `set_adapter(name)` has an
undocumented-in-practice side effect: it sets `requires_grad=False` on every
adapter *other* than the one just activated. Verified empirically
(see git history / PR discussion, or reproduce with the snippet below): once
a leaf parameter's `requires_grad` is `False` at the moment `backward()`
actually runs, PyTorch does **not** populate `.grad` for it -- even though
that parameter's LoRA branch was correctly included in the computation graph
earlier in the same `forward()`, while it *was* the active adapter. Net
effect without the fix: only the last-activated adapter in each batch ever
received a gradient; the other 11 (of 12) adapters' weights never moved from
their random initialization despite loss appearing to decrease (the
always-trainable attention-pool queries and group heads, which aren't
LoRA and aren't touched by `set_adapter`, still learned and could mask the
problem in a training-loss curve).

The fix (`LoRABackbone._reenable_all_lora_grad()`, called after every
`set_adapter()` inside `encode()`): unconditionally force
`requires_grad=True` back on every LoRA parameter across every adapter,
every time. This is safe -- confirmed separately that forward-pass numerics
are governed solely by `active_adapters`/`set_adapter`, not by
`requires_grad`, so re-enabling grad on inactive adapters doesn't change
what a given `encode()` call computes, only whether gradients reach them
later.

```python
# Minimal repro (run once with the fix commented out to see grad go missing):
bb = LoRABackbone(cfg, ["a", "b"])
emb_a = bb.encode(x_a, "a")   # active="a"
emb_b = bb.encode(x_b, "b")   # flips a.requires_grad -> False
(emb_a.sum() + emb_b.sum()).backward()
# without the fix: adapter "a"'s LoRA weights have .grad is None
# with the fix:    both adapters get a populated, nonzero .grad
```

If you ever touch `backbone.py`'s adapter-switching logic, re-run this check
-- it's the kind of bug that produces a plausible-looking decreasing loss
curve while silently training a fraction of the intended parameters.

## Why gradient checkpointing + chunked encoding (important, non-obvious)

The architecture spec calls for LoRA adapters on the patch embedding *and*
all attention Q/K/V/output projections. Patch embedding is the very first
layer, so gradients must flow back through every subsequent frozen layer to
reach it -- in practice this means activation memory is close to full
fine-tuning despite the tiny (~300K-3M) trainable parameter count. LoRA saves
weight-gradient and optimizer-state memory, but not activation memory, when
adapted layers sit at the front of the network.

Empirically, a single forward+backward pass over ~16 studies (many view_key
groups, each triggering its own LoRA-adapter switch) OOM'd a 48GB GPU before
this fix. Two changes bring it back into budget:

1. **Gradient checkpointing** (`backbone.py`, `cfg.backbone.gradient_checkpointing`)
   recomputes activations during backward instead of storing them.
2. **Chunked encoding** (`LoRABackbone.encode`, `cfg.backbone.max_encode_batch`)
   caps how many slices go through a single backbone forward call, regardless
   of how many slices route to one adapter_key across a batch of studies.

Both are configurable in `configs/base.yaml`. If you change the backbone to a
larger model (e.g. `facebook/dinov2-base`) or increase `slices.max_slices_per_series`,
re-check GPU memory headroom -- see `scripts/smoke_test_model.py` /
`slurm/smoke_test.slurm` for a quick way to validate this before a full run.

## Trainable parameter budget

`KneeMRIModel._log_param_budget()` asserts trainable params stay under
`param_budget.max_trainable_params` (default 5M) at model construction time --
this is a hard guardrail for the Efficiency Track, not just a log line.
Checkpoints only persist the trainable subset (`trainable_state_dict()` /
`load_trainable_state_dict()`); the frozen backbone is re-downloaded from the
HF hub at load time rather than duplicated into every checkpoint.

## Losses

`knee_mri/losses.py`: per-label focal loss (`gamma` from config) with
per-label `alpha` derived automatically from each label's base rate in
`train.csv` (rarer positives get higher alpha), and an explicit sample-weight
tensor built from each (study, label) pair's `label_source` string
(`gold` -> 1.0, `weak` -> `weak_label_weight`, `missing`/`uncertain` -> 0.0,
no gradient). See `docs/DATA.md` for how `label_source` columns get produced.

## Efficiency-track logging

`eval.py` and `infer.py` measure wall-clock per study (batched across the
whole backbone forward pass, not per-series) and log it alongside AUC --
`train.py` logs both to wandb every epoch so there's a real number to
optimize against the competition's efficiency formula, not a guess.
