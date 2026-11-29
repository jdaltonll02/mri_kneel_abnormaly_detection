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

### Diagram

One study, end to end. The view types shown are the 6 that occur in the real
`train_series.csv`; each gets its own LoRA adapter, and any other view type
routes to a shared `other` adapter (see the routing section below). For
brevity, only 3 of the 6 branches are drawn in full.

```mermaid
flowchart TB
    subgraph IN["One study: a variable set of series, each a stack of 2D slices"]
        direction LR
        S1["Sagittal_1_1 series<br/>≤64 slices × 224²"]
        S2["Coronal_0_0 series"]
        S3["Axial_1_1 series"]
        SX["… other view types<br/>Sagittal_0_0, Coronal_1_1, Axial_0_0"]
    end

    subgraph ENC["Slice encoder: frozen DINOv2-small (384-d), shared weights"]
        direction LR
        L1["+ LoRA adapter<br/>Sagittal_1_1"]
        L2["+ LoRA adapter<br/>Coronal_0_0"]
        L3["+ LoRA adapter<br/>Axial_1_1"]
        LX["+ LoRA adapter<br/>per view type"]
    end

    S1 --> L1
    S2 --> L2
    S3 --> L3
    SX --> LX

    L1 -- "slice embeddings" --> P1["Attention pool over slices,<br/>then over series<br/>query: Sagittal_1_1"]
    L2 -- "slice embeddings" --> P2["Attention pool<br/>query: Coronal_0_0"]
    L3 -- "slice embeddings" --> P3["Attention pool<br/>query: Axial_1_1"]
    LX -- "slice embeddings" --> PX["Attention pool<br/>per view type"]

    P1 & P2 & P3 & PX -- "one embedding per view type present<br/>(missing views masked out)" --> V

    subgraph V["View-type attention pool: one query per label group"]
        direction LR
        G1["ligament_meniscus<br/>study embedding"]
        G2["oa<br/>study embedding"]
        G3["fluid_inflammatory<br/>study embedding"]
        G4["trauma<br/>study embedding"]
    end

    G1 --> H1["MLP head"] --> O1(["ACL, MCL,<br/>Medial / Lateral Meniscus"])
    G2 --> H2["MLP head"] --> O2(["Medial / Lateral / PF OA"])
    G3 --> H3["MLP head"] --> O3(["Effusion, Synovitis, Baker's"])
    G4 --> H4["MLP head"] --> O4(["Contusion, Fracture"])
```

Trainable: the LoRA adapters, the attention-pool queries, and the group
heads. About 2.1M parameters with 6 adapters, against a 5M budget. The
DINOv2 weights stay frozen and are not stored in checkpoints.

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
`set_adapter()` inside `encode()`/`_encode_chunk()`): unconditionally force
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

## peft `add_adapter()` leaves new adapters frozen -- they never reached the optimizer (critical)

A third bug in the same family. `add_adapter()` creates every adapter after
the first with `requires_grad=False`, and `train.py` builds AdamW from the
params that are trainable *at construction time*. So every adapter except
`adapter_keys[0]` was never in the optimizer: `_reenable_all_lora_grad()`
gave them gradients during forward, but nothing ever stepped them (found by
checking a trained checkpoint: 1 of 12 adapters had nonzero `lora_B`). The
param-budget count also only included one adapter. Fixed by calling
`_reenable_all_lora_grad()` at the end of `LoRABackbone.__init__`; covered by
`test_every_adapter_is_trainable_at_construction`. The true trainable count
is now ~300K per adapter + heads/queries (3.9M with 12 adapters, well under
the 5M budget).

## Gradient checkpointing + multiple adapters: the recompute must re-activate its adapter (critical)

A second, separate bug with the same symptom profile. Gradient
checkpointing discards activations in forward and **re-runs the forward
during `backward()`**. HF's built-in per-layer checkpointing
(`gradient_checkpointing_enable()`) re-runs each encoder layer at backward
time with whatever adapter is active *then* -- which is always the last
`adapter_key` from the forward pass. Every earlier adapter's recompute used
the wrong LoRA weights, so its gradients were simply wrong (measured:
120-160% relative error vs. a non-checkpointed run, on every adapter but the
last). The forward output is unaffected, so loss curves look normal; and
the gradients are nonzero, so the `set_adapter()` check above didn't catch
it. All training runs before this fix were affected.

The fix: HF checkpointing is never enabled. `LoRABackbone.encode()` wraps
each `max_encode_batch` chunk in `torch.utils.checkpoint(...,
use_reentrant=False)` around `_encode_chunk()`, which calls `set_adapter()`
*inside* the checkpointed function -- so the backward-time recompute
re-activates the right adapter itself. Verified to match non-checkpointed
gradients exactly. `tests/test_backbone_multi_adapter_grad.py` now asserts
exactly that (checkpointed grads == non-checkpointed grads, per adapter),
not just "nonzero".

Memory tradeoff: this checkpoints the whole backbone per chunk rather than
per layer, so peak backward memory is one chunk's full activations. If that
OOMs, lower `backbone.max_encode_batch`.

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
   recomputes activations during backward instead of storing them (per
   encode chunk -- see the section above for why not HF's per-layer version).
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

## Multi-GPU training (DistributedDataParallel)

`train.py` supports multi-GPU via `torchrun --standalone --nproc_per_node=N`
(single-GPU/CPU still works unchanged via plain `python -m knee_mri.train`,
no torchrun required -- `world_size = int(os.environ.get("WORLD_SIZE", 1))`
defaults to 1 and the distributed path is simply skipped). `slurm/train.slurm`
always launches via torchrun now, reading the actual allocated GPU count from
`$SLURM_GPUS_ON_NODE` (falling back to `nvidia-smi -L | wc -l`), so
`sbatch --gres=gpu:2 slurm/train.slurm` is the only change needed to go
multi-GPU -- no separate flags.

Two non-obvious things specific to this model's DDP setup:

- **`find_unused_parameters=True` is required, not optional.** Which LoRA
  adapters actually get exercised in `KneeMRIModel.forward()` depends on
  which `adapter_key`s appear in that batch (see the adapter/view-key
  routing section above) -- a rank whose local batch happens to skip an
  adapter_key entirely leaves that adapter's parameters out of the
  computation graph for that step, which DDP's default
  (`find_unused_parameters=False`) treats as an error ("expected to mark a
  variable ready only once" / missing-gradient assertions).
- **Only rank 0 evaluates, checkpoints, logs to wandb, and writes
  metrics/plots** -- against the *full* (non-sharded) validation set. This
  sidesteps having to gather/reduce AUC across ranks (validation is a small
  fraction of epoch time, not worth the complexity), but means every rank
  must stay in lockstep around it: non-main ranks skip straight to a
  `dist.barrier()` while rank 0 evaluates, and rank 0's early-stop decision
  is broadcast to every rank before anyone decides whether to break the
  epoch loop -- without that broadcast, a rank that decided differently
  would hang forever waiting at a collective op rank 0 never reaches.

Gradient sync currently happens on every micro-batch's `backward()`, not
just at the grad-accumulation boundary (correct, since gradients still
accumulate additively across synced micro-steps, just with
`grad_accum_steps`x more all-reduce calls than strictly necessary). Wrapping
the non-final micro-steps of each accumulation cycle in `model.no_sync()`
would cut this if communication overhead ever becomes the bottleneck --
not done yet since it added complexity without an observed need.

Verified via a 2-GPU debug-partition smoke test on synthetic data before
being trusted on the real training run: confirmed no NCCL errors/hangs, a
single (non-duplicated) checkpoint + metrics/plots written, and correct
per-epoch progress with no rank desynchronization across 3 epochs.

## Efficiency-track logging

`eval.py` and `infer.py` measure model-forward time per study (batched across the
whole backbone forward pass, not per-series) and log it alongside AUC;
`infer.py` also logs end-to-end wall-clock including DICOM decode, which is
the number the Efficiency Track actually scores --
`train.py` logs both to wandb every epoch so there's a real number to
optimize against the competition's efficiency formula, not a guess.
