# Project overview: problem, motivation, approach

This page explains what we are trying to do and why the repo is built the way
it is. For the details, see [ARCHITECTURE.md](ARCHITECTURE.md) (the model) and
[DATA.md](DATA.md) (data schema, storage, labels).

## The problem

The **RSNA Knee MRI Abnormality Detection** Kaggle competition
(`rsna-knee-abnormality-detection`) asks for a model that reads one knee MRI
study and predicts the probability of **12 findings**:

| Group | Findings |
|---|---|
| Ligament / meniscus | ACL, MCL, Medial Meniscus, Lateral Meniscus |
| Osteoarthritis | Medial OA, Lateral OA, PF OA |
| Fluid / inflammatory | Effusion, Synovitis, Baker's |
| Trauma | Contusion, Fracture |

It is a multi-label problem, scored per label by AUC and averaged (macro
AUC). A patient can have any combination of findings.

### What makes it hard

1. **A study is not one image.** Each study is a variable set of DICOM
   series (sagittal, coronal and axial planes, with and without fat
   suppression), and each series is a variable stack of 2D slices. Some
   studies are missing whole views. The model has to combine whatever is
   there.
2. **Almost no gold labels.** `train.csv` has 4,407 studies, but only **58**
   have expert labels. The other 4,349 have only a free-text radiology report
   and empty label columns. Training on the 58 alone gives about 45 studies
   per fold and a validation set of about 13 (fold 0 has one MCL positive).
3. **The data is big.** The archive is about 250 GB and about 400 GB once
   extracted, with roughly 24,000 series. That is too big for the shared
   `/data` quota.
4. **Submission rules.** Scoring runs as a Kaggle notebook on a hidden test
   set (about 1,300 studies) with **no internet** and a **9-hour limit**.
   Kaggle's P100 GPU isn't supported by its own PyTorch build, so in practice
   inference runs on CPU.
5. **Efficiency Track.** We are targeting the competition's Efficiency
   Track, which rewards a small trainable model, a small checkpoint and fast
   inference, not just raw AUC.

## Motivation for the approach

Each design choice answers one of the problems above:

| Problem | Choice | Why |
|---|---|---|
| Few labels, Efficiency Track | **Frozen pretrained 2D backbone** (DINOv2-small) plus small **LoRA adapters** | Pretrained features need far less labeled data than training from scratch. Only about 2.1M parameters are trainable (budget: 5M, enforced in code), so checkpoints stay small. |
| Different MRI sequences look very different | **One LoRA adapter per view type** (plane × fluid-sensitive × fat-suppressed). The 6 types that actually occur each get one; rare types share an `other` adapter. | Each sequence gets its own tuning without duplicating the backbone. |
| Variable slices, series and views | **Hierarchical attention pooling**: slice → series → view type → study | Handles any number of slices or series, and masks out missing views instead of imputing them. |
| Findings cluster by anatomy | **One study embedding per label group** (4 groups), each with a small MLP head | Related findings share a representation; unrelated ones don't compete for it. |
| Rare positives | **Focal loss** with per-label alpha from base rates | Keeps the loss from being dominated by easy negatives. |
| Only 58 gold labels | **Weak labels from the reports**: an LLM (Gemini 2.5 Flash on Vertex AI) reads each report and fills a 12-field yes/no schema | Turns the 4,349 unlabeled studies into training signal. Weak labels are used per label only if they agree with gold at **F1 ≥ 0.85**, and they get a lower loss weight (0.4 vs 1.0 for gold). |
| Data too big for `/data` | Decode DICOMs once into a **preprocessed slice cache** (float16, 64 slices × 224² per series, about 75 GB) | Training reads compact arrays instead of decoding DICOMs every epoch. |
| No internet at scoring time | A **standalone inference notebook** (`kaggle_submission/`) with a bundled wheelhouse, a DINOv2 cache and the checkpoint | Has no dependency on this repo or the cluster. |

Reports exist only for training studies (`test.csv` has no `Report`), so
the reports can serve only as a labeling source, never as a model input.

## The end-to-end pipeline

```mermaid
flowchart LR
    subgraph K["Kaggle"]
        KD[("Competition data<br/>~250 GB archive")]
        NB["Submission notebook<br/>offline, CPU, ≤9 h"]
        LB(["Leaderboard<br/>macro AUC + efficiency"])
    end

    subgraph B["Babel cluster (any node; data on /data)"]
        DL["prepare_data.slurm<br/>download to /scratch"]
        RAW[("raw DICOMs + CSVs")]
        CACHE["prepare_data.slurm<br/>build cache to /data"]
        SC[("slice cache<br/>~75 GB float16")]
        WL["weak_labels.slurm +<br/>validate_labeler.slurm"]
        LAB[("labels_with_weak.csv<br/>gold + weak")]
        TR["train.slurm<br/>LoRA + attention pooling"]
    end

    LLM["Gemini 2.5 Flash<br/>Vertex AI"]
    CK[("best.pt<br/>/data, persistent")]

    KD --> DL --> RAW --> CACHE --> SC
    RAW -- "reports" --> WL
    WL <--> LLM
    WL --> LAB
    SC --> TR
    LAB --> TR
    TR --> CK
    CK -- "upload as Kaggle dataset" --> NB
    KD -- "hidden test set" --> NB
    NB --> LB
```

Training, labeling and local evaluation all run on the cluster through
`slurm/*.slurm`. Only the final scored inference runs on Kaggle, because the
test set is hidden. The slice cache lives on cluster-wide `/data`, so jobs
run on any node; the raw download only passes through some node's `/scratch`
while the cache is built (see [DATA.md](DATA.md)).

## Status (2026-11-29)

**Done:**
- The full pipeline (data, model, training, inference, weak labeling) is
  built and passes a synthetic-data smoke test, including multi-GPU (DDP).
- Several silent training bugs are fixed: LoRA adapters that never received
  gradients, adapters missing from the optimizer, and wrong gradients under
  checkpointing. See [ARCHITECTURE.md](ARCHITECTURE.md).
- The real schema is confirmed against the competition files.
- The Kaggle notebook ran end to end on CPU (2026-08-16), with an earlier
  checkpoint, in a local copy of Kaggle's file layout.

**Not working yet:**
- **No model learns on real data yet.** The last real run (2026-09-24,
  gold labels only) reached val macro AUC 0.51 and then fell to 0.46, about
  chance. With 58 gold studies this is expected; it is why weak labels
  matter.
- **Weak labeling needs a rerun.** The 2026-08-17 run lost 3,986 of 4,407
  reports to Vertex AI rate limits. Only 2 labels (Medial Meniscus, Medial
  OA) cleared the F1 bar. The labeler now paces itself (20 requests/min) and
  retries on rate-limit errors, but hasn't been rerun since.
- **The data must be rebuilt.** The `/data` slice cache disappeared.
  `slurm/prepare_data.slurm` rebuilds it on any node with enough `/scratch`.

## Plan

1. **Rebuild the data** (`sbatch slurm/prepare_data.slurm`, about 3 h once
   it starts).
2. **Rerun weak labeling** on all 4,407 reports and validate against the 58
   gold studies. This is the most important step: without it there is not
   enough labeled data.
3. **Train on gold + weak labels.** Track `val/weak_macro_auc` (about 880
   val studies) alongside gold `val/macro_auc` (about 13). Then run all 5
   folds.
4. **Iterate** on the weak-label threshold and weight, the backbone size,
   and slices per series, within the parameter budget and the 9-hour CPU
   limit.
5. **Submit**: upload `best.pt` to the `rsna-knee-artifacts` Kaggle dataset,
   sync any model-code changes into `kaggle_submission/knee_infer.py`, and
   run the notebook.

## Risks and open questions

- **Weak-label quality** sets the ceiling. Gold has only 58 studies, so the
  per-label agreement estimates are noisy. Some labels (MCL, Fracture) have
  too few gold positives to validate at all.
- **The condition definitions** in the LLM prompt
  (`weak_labels/llm_labeler.py` → `LABEL_DEFINITIONS`) were written for this
  project and haven't been checked against a clinical reference.
- **`/data` space is tight.** The 75 GB cache leaves about 23 GB free. If the
  quota fills, request more storage or shrink the cache (uint8 + compression).
- **Inference code drift.** The Kaggle notebook has its own copy of the model
  code. Any change to `knee_mri/` preprocessing or model code must be copied
  across, or the submission will silently mismatch the checkpoint.
