# Data

## ⚠️ Data lives on node-local scratch, not the shared /data NFS mount

`paths.data_root` defaults to `/scratch/jgibson2/rsna_challenge` --
node-local NVMe on **babel-t9-20**, not the cluster-wide
`/data/user_data/jgibson2` NFS mount. This was a deliberate tradeoff: the
full RSNA dataset's ~650GB peak extraction footprint didn't fit in the
~372GB of headroom left on the `/data` quota (other projects there already
use ~628GB of the 1TB quota), while `/scratch` had 2TB free. See "Why the
full download needed more room" below for the numbers.

Consequences:

- All `slurm/*.slurm` scripts that touch this data pin
  `#SBATCH --nodelist=babel-t9-20`. If you ever need to run on a different
  node, either drop the pin and reference the cross-mounted path
  (`/compute/babel-t9-20/jgibson2/...` -- note this *replaces* that node's
  `/scratch` root, it does not nest another `/scratch/` underneath it; this
  cluster mounts every node's `/scratch` onto every other node this way), or
  re-point `data_root` at `/data` and re-run `scripts/download_data.py`
  there once space allows.
- **The interactive dev shell's underlying node can silently change across
  a session** (observed directly: `hostname` returned `babel-t9-20` earlier
  in the session that did the download, then `babel-x5-20` later in the
  same conversation, with no visible reconnection). A synthetic fixture
  written via a bare path like `/scratch/jgibson2/...` from an interactive
  command can therefore land on a node a `--nodelist=babel-t9-20`-pinned
  SLURM job never sees, causing a confusing `FileNotFoundError` that looks
  like data loss but isn't. **Always write through the explicit
  `/compute/babel-t9-20/jgibson2/...` cross-mount path from interactive
  commands** when the target is meant to be read by a job pinned to that
  node -- never rely on the interactive shell's current node matching it.
- If node babel-t9-20 is ever decommissioned or rebooted with scratch wiped,
  this data (including checkpoints) goes with it -- there's no automatic
  backup of `/scratch`. Copy anything you want to keep long-term (final
  checkpoints, submission files) to `/data/user_data/jgibson2` explicitly.
- `/scratch` is shared with other users on this node (not a per-project
  quota) -- its free space can move for reasons outside this project.

## Expected layout (under `paths.raw_dir`, default `/scratch/jgibson2/rsna_challenge/raw`)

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
generate_synthetic_dataset(Path("/scratch/jgibson2/rsna_challenge/synthetic/my_test"), n_studies=40, n_gold_labeled=40)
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
merged CSV instead of `train.csv` (not yet wired as a CLI flag -- see
`README.md` for the manual steps).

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
the same time* (~650GB). Check free space on the target filesystem (`df -h`
on whatever `cfg.paths.raw_dir` resolves to) before running. Never let this
target the home directory -- home quotas on this cluster are far too small
(order 100GB total) and filled completely during initial testing of this
download. `data_root` now defaults to `/scratch/jgibson2/rsna_challenge`
(node-local, 2TB free) rather than `/data/user_data/jgibson2` (only ~372GB
headroom there) for exactly this reason -- see the warning at the top of
this file.

Header/schema verification against `configs/base.yaml` is already done (see
"Real schema" above) -- if Kaggle ever changes the competition files,
re-diff and update `series_csv`/`labels.groups` accordingly; the loaders
raise loudly on a mismatch rather than silently guessing.
