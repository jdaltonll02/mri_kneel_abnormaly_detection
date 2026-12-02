# Knee MRI Multi-Finding Classifier

Multi-label (12-condition) knee MRI abnormality classifier for the RSNA Knee
MRI Abnormality Detection Kaggle challenge: frozen 2D foundation-model slice
encoder + per-view-type LoRA adapters + hierarchical attention pooling
(slice -> series -> view-type -> per-label-group study embedding), built for
the competition's Efficiency Track (small trainable-param budget, fast
inference, small checkpoint).

See `docs/OVERVIEW.md` for the problem, motivation and plan, `docs/ARCHITECTURE.md` for the model design and `docs/DATA.md` for the
expected data schema and flagged assumptions (the real Kaggle files weren't
available when this repo was built -- confirm column names before trusting
results on real data).

## Setup

```bash
bash scripts/setup_env.sh          # creates the `rsna-knee` conda env
conda activate rsna-knee
```

Everything heavy lives outside this repo, under
`/data/user_data/jgibson2/rsna_challenge/` (persistent and readable from any
node, so no job is pinned to a node): competition CSVs, the preprocessed
slice cache training reads, checkpoints, results, wandb. The raw DICOM
download is only staged temporarily on some node's `/scratch` while the
cache is built. See `configs/base.yaml` -> `paths` and `docs/DATA.md`.

This project runs on the CMU Babel SLURM cluster (account `en09`). The
interactive dev session this repo was built in runs inside an 8GB/4-CPU
keepalive job -- **real training and even full-model sanity checks must go
through `sbatch`**, not the interactive shell (see `slurm/`).

## Quickstart: synthetic-data smoke test

No real Kaggle data is required to validate the pipeline works:

```bash
sbatch slurm/smoke_test.slurm            # generates synthetic data, overfits a tiny batch, asserts loss decreases
sbatch slurm/train.slurm \
  --override paths.raw_dir=/data/user_data/jgibson2/rsna_challenge/synthetic/<your-dir> \
  --override training.use_slice_cache=false \
  --override wandb.mode=disabled          # short real train run on synthetic data
```

## Repo layout

```
configs/base.yaml         # single source of truth: paths, backbone, LoRA, label groups, training hparams
knee_mri/
├── data/                 # dicom_io, view_routing, synthetic data generator, StudyDataset
├── models/                # attention_pool, LoRA backbone, fusion (KneeMRIModel), heads
├── weak_labels/           # LLM report labeler + validation/merge against gold labels
├── losses.py              # focal loss, base-rate alpha, gold/weak sample weighting
├── train.py, eval.py, infer.py
└── utils/                 # config loading, wandb wrapper, batch<->device helper
scripts/
├── setup_env.sh
└── smoke_test_model.py    # pipeline-correctness overfit test (run via slurm/smoke_test.slurm)
slurm/                     # one .slurm script per stage; sbatch slurm/<name>.slurm [args]
notebooks/submission.ipynb # inference via the knee_mri package, Kaggle-notebook-shaped
kaggle_submission/         # the standalone Kaggle submission notebook (no internet, <=9h);
                           # knee_infer.py is its source of truth -- keep ports in sync
                           # with knee_mri/ whenever preprocessing/model code changes
docs/OVERVIEW.md, docs/ARCHITECTURE.md, docs/DATA.md
```

## Running each stage

All scripts take `--config configs/base.yaml` (default) and
`--override key.path=value` (OmegaConf dotlist) for one-off changes without
editing the YAML.

```bash
# Train (stratified split, focal loss, wandb logging, checkpoints best-by-val-macro-AUC).
# Each run writes to <checkpoint_dir>/<run-tag>/{best,last}.pt and
# <results_dir>/<run-tag>/ -- run-tag defaults to fold<k>-<SLURM_JOB_ID> (or
# pass --run-name). A preempted job is requeued and resumes from its last.pt.
sbatch slurm/train.slurm --override training.val_fold=0

# Multi-GPU: override --gres at submit time, train.py auto-detects the GPU
# count and switches to DistributedDataParallel -- no other flags needed.
# See docs/ARCHITECTURE.md's "Multi-GPU training" section for the details
# (find_unused_parameters, rank-0-only checkpointing/logging) if you touch this.
sbatch --gres=gpu:2 slurm/train.slurm --override training.val_fold=0

# Inference -> submission.csv
sbatch slurm/infer.slurm --checkpoint /data/user_data/jgibson2/rsna_challenge/checkpoints/<run-tag>/best.pt --test-dir <dir with test_series.csv + test_series/>

# Weak-label pipeline (needs the credentials for configs/base.yaml's
# weak_labels.provider -- default vertex_ai: GOOGLE_APPLICATION_CREDENTIALS,
# GCP_PROJECT_ID, GCP_LOCATION. Copy .env.example to .env (gitignored) and
# fill it in; picked up automatically. Results are cached to *.partial.jsonl
# as they arrive, so a rerun/requeue only pays for unfinished reports.)
sbatch slurm/weak_labels.slurm --reports-csv <path> --output <path>
sbatch slurm/validate_labeler.slurm --gold-csv <raw>/train.csv --output-dir <processed>/ \
  --unlabeled-reports-csv <path-to-all-reports>
```

`validate_labeler.slurm` prints a per-label agreement table (accuracy /
precision / recall / F1 of weak vs. gold labels) and only feeds weak labels
for labels that clear `weak_labels.agreement_f1_threshold` (default 0.85 F1)
into the merged training CSV -- see `docs/DATA.md` -> label_source provenance.

## wandb

Runs log to the `knee-mri-rsna` project (`configs/base.yaml` -> `wandb`).
Set `--override wandb.mode=disabled` for throwaway/debug runs so they don't
clutter the project.

## Getting the real data

```bash
sbatch slurm/prepare_data.slurm    # any node: download -> /scratch staging -> /data slice cache (~3h)
```

SLURM can't schedule on free `/scratch` space, so `prepare_data.slurm` checks
for ~850GB itself and, if the node is short, resubmits itself with that node
excluded. It deletes its `/scratch` staging when it finishes. Node-local
`/scratch` is wiped on reboot (that's how the first download was lost,
2026-09-18), so nothing that matters lives there -- training reads the
`/data` slice cache and runs on any node. See `docs/DATA.md`. Every job needs
an explicit `--qos` (the slurm scripts set it).

## Real-data schema (confirmed, no longer an assumption)

The real `train.csv` / `train_series.csv` / `sample_submission.csv` headers
were confirmed against the downloaded files and `configs/base.yaml` matches
exactly (verified by an automated header diff). Two corrections from the
architecture spec's underscore-style naming, both already applied:

- **Label names use spaces** (and one apostrophe: `Baker's`), not
  underscores -- copied verbatim from the real header.
- **DICOM images live under `train_series/`**, not `train_images/`.

See `docs/DATA.md` for the full real schema, and the real `view_key`
frequency finding (only 6 of 12 possible combinations actually occur, since
`Fluid_Sensitive`/`Fat_Suppression` turn out to be perfectly correlated per
plane in this dataset).

## Remaining assumptions to confirm

1. **Backbone**: `facebook/dinov2-small` (384-dim, swappable via
   `configs/base.yaml` -> `backbone.name`; also update `backbone.hidden_dim`
   to match).
2. **LoRA target modules**: patch embedding + attention Q/K/V/output
   projection (`configs/base.yaml` -> `lora.target_modules`), verified
   against DINOv2's actual module names.
3. **Weak-label condition definitions** (`weak_labels/llm_labeler.py` ->
   `LABEL_DEFINITIONS`) are plain-language descriptions I wrote for this
   pipeline, not sourced from a clinical reference -- review before trusting
   weak labels for training.
4. **Weak-label model**: defaults to `gemini-2.5-flash` via Vertex AI
   (`configs/base.yaml` -> `weak_labels.provider`/`model`; see the comments
   there for why it moved off Anthropic). Switching provider/model is a
   cost/quality tradeoff only you can make for your budget.
