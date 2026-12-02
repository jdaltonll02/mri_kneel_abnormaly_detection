# Data

## Where the data lives (changed 2026-11-30)

**Everything durable is on persistent `/data`, readable from any node:**
`paths.data_root` = `paths.persist_root` = `/data/user_data/jgibson2/rsna_challenge`
holds the competition CSVs and the public test DICOMs (`raw/`), the slice
cache (`slice_cache/`, ~75GB), `processed/` (weak labels), checkpoints,
results and wandb. No slurm script pins a node.

**Only the raw download touches `/scratch`, and only temporarily.**
`slurm/prepare_data.slurm` runs on whatever node SLURM picks:

1. It checks that node's `/scratch` for ~850GB free. The download peaks at
   about 800GB, because kagglehub keeps the ~265GB archive next to the
   extracted DICOMs. SLURM can't schedule on this (`TmpDisk=0` on Babel), so
   if the node is short the job resubmits itself with
   `--exclude=<that node>` and exits. It gives up after excluding 20 nodes.
2. It downloads into `/scratch/jgibson2/rsna_challenge/staging_<jobid>`.
3. It builds the slice cache into `/data` and copies the CSVs and the small
   `test_series/` (3 public test studies, for `infer.slurm`) into `raw/`.
4. It deletes the staging dir on exit, whether the job succeeded or failed.

The cache build is resumable, so a rerun only re-pays the ~2.5h download + extraction.

**Why (2026-11-29 to 2026-11-30):** the earlier `/data` cache had vanished
and `/data` looked too full (28GB free), so data briefly moved to one node's
`/scratch` with every job pinned there. Finding a node didn't work: the first
pick (babel-o9-24) went into drain-for-reboot the same day, and the job
pinned to the second (babel-m5-24) sat in the queue for ~23 hours.
On 2026-11-30, `/data` had 98GB free, enough for the 75GB cache, so data
moved back to `/data`. **Watch the margin:** with the cache built, about 23GB
is left for checkpoints, wandb and other projects. If the quota fills again,
the options are a quota or group allocation request, or a smaller cache
(uint8 + compression).

## Previous layout (2026-09-24 to 2026-11-29; same idea, two separate pinned jobs)

**Persistent, on `/data`, readable from any node:**
`paths.data_root` = `/data/user_data/jgibson2/rsna_challenge` holds the
competition CSVs (`raw/`), the **preprocessed slice cache**
(`slice_cache/`), checkpoints, results and wandb. Training reads the cache,
so training/eval jobs are no longer pinned to a node.

**Temporary, on one node's `/scratch`:** the raw DICOM download (~250GB
archive, ~400GB extracted, ~650GB peak), which is too big for the `/data`
quota. It is only needed to build the cache, and to run `infer.py` on local
DICOMs.

**Why it changed:** the first full download lived only on babel-t9-20's
node-local `/scratch`, and a node reboot on 2026-09-18 wiped it (with every
checkpoint). Node-local `/scratch` does not survive reboots. Don't keep
anything there that you can't regenerate.

### Rebuilding from scratch

```bash
sbatch slurm/download_data.slurm          # -> babel-t9-20:/scratch/jgibson2/rsna_challenge/raw_staging (CPU QOS, ~2h)
sbatch --dependency=afterok:<download job> slurm/build_cache.slurm   # same node; writes /data slice_cache + raw CSVs
```

`build_cache.slurm` must run on the node that holds the download (both
scripts pin `--nodelist=babel-t9-20`). It is resumable (existing series
are skipped) and writes `slice_cache/manifest.json` last. `StudyDataset`
refuses a cache whose manifest is missing, incomplete, or was built with
different `slices.*` settings, so changing `max_slices_per_series`,
`image_size` or `percentile_clip` means rebuilding. The cache stores float16
`(S, image_size, image_size)` arrays in `[0,1]` (the output of
`dicom_io.series_to_array`), and `tests/test_slice_cache.py` checks that it
matches the live DICOM pipeline. Inference (and the Kaggle notebook) always
decodes DICOMs.

### Cluster gotchas that still apply

- **The interactive dev shell's node can change silently mid-session**
  (observed several times). Anything written to `/tmp` or `/scratch` from an
  interactive command may be on a different node than the one a job runs on.
  Write shared inputs to `/data`.
- **Submit with an explicit QOS.** `sbatch` rejects jobs without one
  ("Invalid qos specification"). GPU jobs use `preempt_qos`; CPU-only jobs
  (download, cache build, weak labels) use `preempt_cpu_qos`. The slurm
  scripts set this already.
- `/scratch` on a node is shared with other users -- free space can change.

## Expected layout (competition download; CSVs are copied to `paths.raw_dir` by build_slice_cache.py)

```
raw/
├── train.csv                 # StudyInstanceUID, Report, + 12 gold label columns (partial coverage)
├── train_series.csv          # StudyInstanceUID, SeriesInstanceUID, Anatomical_Plane, Fluid_Sensitive, Fat_Suppression
├── sample_submission.csv     # StudyInstanceUID + 12 label columns (submission schema)
└── train_series/              # yes, same name as the CSV above -- no collision (file vs. dir)
    └── <StudyInstanceUID>/
        └── <SeriesInstanceUID>/
            └── *.dcm
```

## Real schema (confirmed 2026-08-08 against the actual competition files)

`configs/base.yaml` is verified against the real `train.csv` / `train_series.csv`
/ `sample_submission.csv` -- confirmed by an automated diff of real headers
against `label_names(cfg)` (see `tests/`). Two things differ from the
architecture spec's underscore-style naming:

- **Label names use spaces (and one apostrophe)**, copied verbatim from the
  real header: `ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA,
  Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture`.
  Grouping (for the shared-representation heads, see `docs/ARCHITECTURE.md`)
  matches the original design exactly, just with the real strings:
  - **ligament_meniscus**: ACL, MCL, Medial Meniscus, Lateral Meniscus
  - **oa**: Medial OA, Lateral OA, PF OA
  - **fluid_inflammatory**: Effusion, Synovitis, Baker's
  - **trauma**: Contusion, Fracture
- **The DICOM image directory is named `train_series/`**, not `train_images/`
  (`paths.dicom_root` in `configs/base.yaml`) -- same
  `<StudyInstanceUID>/<SeriesInstanceUID>/*.dcm` layout otherwise.

**Real-data finding that validates the architecture's "don't hardcode 12
groups" design**: only **6** distinct `view_key`s actually occur at
meaningful frequency in the real `train_series.csv` (not up to 12) --
`Fluid_Sensitive` and `Fat_Suppression` turn out to be perfectly correlated
per plane in this dataset (a sequence is either both-0 or both-1, never
mixed), which is a real acquisition-protocol pattern, not a data quality
issue. `view_routing.resolve_adapter_groups` logs the real frequency table;
confirm it still looks like this if the data is ever refreshed.

`view_routing.load_series_table()` and `losses.compute_label_alphas()` both
raise a clear error (not a silent mismatch) if a configured column name isn't
found in the actual CSV, so a future schema change on Kaggle's end will fail
loudly rather than silently mis-train.

## Download history

**2026-09-18: the babel-t9-20 `/scratch` copy described below was wiped by a
node reboot** (found 2026-09-24; checkpoints lost too). Re-downloaded
2026-09-24 as staging for the `/data` slice cache.

The first full download attempt targeted `/data/user_data/jgibson2` and hit
a hard disk-space wall during extraction (safely aborted, no corruption --
disk-space monitoring killed the process before it filled the shared quota).
That partial data (1493/4407 studies, ~34%) plus all metadata was confirmed
against the real schema below, then the whole project was moved to
`/scratch` (see above) and a fresh full download completed there with ~2TB
of headroom instead of ~372GB. **All 4407/4407 training studies are now
present** under `/scratch/jgibson2/rsna_challenge/raw/train_series/` --
verified by directory count matching `train_series.csv`'s unique study
count exactly, and spot-checked by loading real studies end-to-end through
`StudyDataset` (correct per-view tensor shapes, correct ImageNet
normalization). The redundant partial copy on `/data/user_data/jgibson2` was
deleted afterward, restoring that quota to its pre-project baseline (627GB
used / 398GB free).

The pipeline still handles partial/missing DICOMs gracefully as a general
property -- `StudyDataset` drops any `study_id` with no on-disk series and
logs how many (see `data/dataset.py`) -- this just isn't currently exercised
since the full dataset is present.

### Why the full download needed more room than /data had

`kagglehub` downloads the whole archive, extracts it, *then* deletes the
archive -- so peak disk usage is archive size + extracted size at once.
Measured during the aborted attempt: archive ≈ 247GB, and 1493/4407 studies
(34%) extracted to 136GB, extrapolating to **~400GB for the full extracted
dataset**. Peak usage during a from-scratch extraction is therefore
**~650GB**, and even the *steady-state* fully-extracted dataset alone
(~400GB) is tight against this filesystem's numbers:

- Total quota on `/data/user_data/jgibson2`: **1TB**
- Already used by other (non-RSNA) projects: **~628GB**
- Headroom left for this project: **~372GB long-term, less during a raw
  from-scratch extraction's transient peak**

**Before re-running `scripts/download_data.py` or `slurm/download_data.slurm`**,
either free up space elsewhere on this quota, request a quota increase, or
point `paths.raw_dir` at a different filesystem with more room -- re-running
blind will very likely repeat the same abort partway through, having spent
~55 minutes re-downloading the archive from scratch for no net gain (there's
no incremental/resumable download in kagglehub for this).

## Synthetic data (for testing without real data)

`knee_mri/data/synthetic.py` generates a small fixture dataset -- fake DICOMs
(a mix of uncompressed Explicit VR Little Endian and RLE-Lossless-compressed,
to exercise `dicom_io.py`'s multi-transfer-syntax path), `train.csv`,
`train_series.csv`, `sample_submission.csv`. It is **not** representative of
real MRI images or real label correlations -- it exists purely to validate
that the data/model/training pipeline runs correctly end to end. Generate it
with:

```python
from pathlib import Path
from knee_mri.data.synthetic import generate_synthetic_dataset
generate_synthetic_dataset(Path("/data/user_data/jgibson2/rsna_challenge/synthetic/my_test"), n_studies=40, n_gold_labeled=40)
```

`scripts/smoke_test_model.py` and the `slurm/*.slurm` scripts' example
invocations use this generator when no real data is present.

## label_source provenance

`StudyDataset` (in `data/dataset.py`) reads an optional `{label}__source`
column per label (values: `gold`, `weak`, `uncertain`, `missing`) from
whatever labels DataFrame it's given. `train.py` currently trains on
`train.csv` directly, where every present value is implicitly `gold` (see
`__getitem__`'s default). The weak-label pipeline
(`knee_mri/weak_labels/validate_labeler.py::merge_weak_labels`) produces the
richer merged DataFrame -- gold where available, weak where the label passed
validation, otherwise missing -- with explicit `{label}__source` columns per
(study, label) pair. To train on gold+weak labels, point `train.py` at that
merged CSV instead of `train.csv`:
`--override paths.train_csv=<abs path>/labels_with_weak.csv` (an absolute
path overrides `raw_dir`).

**Only 58 of the 4,407 studies in the real `train.csv` have gold labels**
(checked 2026-09-24; the other 4,349 have a `Report` and all-NaN labels).
Gold-only training therefore learns from ~45 studies per fold and validates
on ~13 (MCL: 1 positive in fold-0 val), so weak labels from the reports are
the main training signal, not an add-on. `train.py` drops studies with no
usable label from both splits (they'd cost compute for zero gradient) and
logs `val/weak_macro_auc` (AUC vs. weak labels on val studies) alongside the
gold `val/macro_auc` -- noisier-to-trust but far larger. `test.csv` has only
`StudyInstanceUID`: no reports at inference time.

## Getting real data

Competition: `rsna-knee-abnormality-detection`. Once you've accepted the
competition rules on kaggle.com and have `~/.kaggle/kaggle.json` (or
`KAGGLE_USERNAME`/`KAGGLE_KEY` env vars) configured:

```bash
python scripts/download_data.py   # downloads straight to cfg.paths.raw_dir via kagglehub
```

**⚠️ This dataset is large (~250GB archive, ~400GB extracted).** `kagglehub`
downloads the full archive, extracts it, then deletes the archive -- so peak
disk usage during extraction is roughly archive size + extracted size *at
the same time* (~650GB). Check free space on the staging node's `/scratch`
(`df -h`) before running. Never let this target the home directory (quota
~100GB, filled completely during initial testing) or `/data` (not enough
quota headroom) -- `scripts/download_data.py` therefore requires an explicit
`--output-dir`. See "Where the data lives" at the top of this file.

Header/schema verification against `configs/base.yaml` is already done (see
"Real schema" above) -- if Kaggle ever changes the competition files,
re-diff and update `series_csv`/`labels.groups` accordingly; the loaders
raise loudly on a mismatch rather than silently guessing.
