"""Standalone, self-contained inference module for the Kaggle notebook submission.

Deliberately independent of the `knee_mri` package / SLURM-cluster pipeline in
the rest of this repo (no OmegaConf, no cluster paths, no training code) --
this is a from-scratch port of just the inference path so the Kaggle notebook
has no dependency on this repo's config system or filesystem layout, and
won't break if that side of the project changes. All hyperparameters needed
to rebuild the model are read directly out of the checkpoint's embedded
`cfg` dict (a plain nested dict -- see train.py's `torch.save(...)` call in
the main repo) rather than from a config file.

Mirrors (by direct port, not import) knee_mri/data/dicom_io.py,
knee_mri/data/view_routing.py, knee_mri/data/dataset.py, and
knee_mri/models/{attention_pool,backbone,heads,fusion}.py as of the commit
that produced the checkpoint this is meant to run. If the training-side
architecture changes, re-port the affected pieces here -- there is
intentionally no shared code path enforcing they stay in sync.
"""
import math
import os
import re

# Must be set before any transformers/huggingface_hub import -- local_files_only=True
# on from_pretrained() alone was NOT sufficient in practice (observed on Kaggle:
# it still attempted an HTTP HEAD request for file metadata, which then hard-fails
# since internet is disabled for a valid competition submission). These env vars
# force fully offline behavior at the library level instead of per-call.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from pydicom.pixels import apply_voi_lut
from transformers import AutoModel

try:
    # peft's optional torchao-quantization dispatch path raises ImportError
    # (rather than returning False) when torchao is present but below its
    # minimum supported version -- observed on Kaggle: pre-installed peft
    # 0.19.1 requires torchao>=0.16.0, but pre-installed torchao is 0.10.0.
    # We never use torchao-quantized layers (plain nn.Linear LoRA targets
    # only), so this dispatcher should just be skipped, not fatal -- patch
    # the check to a no-op rather than fight package version pinning.
    import peft.tuners.lora.torchao as _peft_torchao

    _peft_torchao.is_torchao_available = lambda: False
except Exception:
    pass

try:
    import pylibjpeg  # noqa: F401
    import gdcm  # noqa: F401
except ImportError as e:
    raise ImportError(
        "pylibjpeg and/or python-gdcm are not installed -- some DICOM transfer "
        "syntaxes (JPEG Lossless, JPEG2000) will fail to decode. These must be "
        "pre-installed from the offline wheelhouse dataset (internet is "
        "disabled during scoring)."
    ) from e


# ============================== DICOM I/O ===================================
# Ported verbatim from knee_mri/data/dicom_io.py.

def read_dicom_pixel_array(path):
    """Returns a 2D float32 array in native pixel units, or None on decode failure."""
    try:
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim != 2:
            arr = arr[0] if arr.ndim == 3 else arr.reshape(arr.shape[-2:])
        try:
            arr = apply_voi_lut(arr, ds).astype(np.float32)
        except Exception:
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            arr = arr * slope + intercept
        if not np.isfinite(arr).all():
            return None
        return arr
    except Exception:
        return None


def _natural_sort_key(path):
    """Numeric-aware filename order ("2.dcm" < "10.dcm") -- must match
    knee_mri/data/dicom_io.py exactly, since it decides which slices the
    uniform subsample keeps."""
    name = getattr(path, "name", str(path))
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def load_series_slices(dicom_paths, max_slices):
    paths = sorted(dicom_paths, key=_natural_sort_key)
    if len(paths) > max_slices:
        idx = np.round(np.linspace(0, len(paths) - 1, num=max_slices)).astype(int)
        idx = sorted(set(idx.tolist()))
        paths = [paths[i] for i in idx]
    slices = []
    for p in paths:
        arr = read_dicom_pixel_array(p)
        if arr is not None:
            slices.append(arr)
    return slices


def compute_series_percentiles(slices, low, high):
    stacked = np.concatenate([s.reshape(-1) for s in slices])
    lo, hi = np.percentile(stacked, [low, high])
    if hi <= lo:
        hi = lo + 1e-6
    return float(lo), float(hi)


def normalize_slice(arr, lo, hi):
    arr = np.clip(arr, lo, hi)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def slice_to_tensor(arr01, image_size, mean, std):
    t = torch.from_numpy(arr01).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)
    t = t.squeeze(0).repeat(3, 1, 1)
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    return (t - mean_t) / std_t


# ============================ View routing ==================================
# Ported verbatim from knee_mri/data/view_routing.py (routing/mapping only --
# adapter-vocabulary *fitting* isn't needed at inference time, the fitted
# adapter_map ships inside the checkpoint).

def make_view_key(plane, fluid_sensitive, fat_suppression):
    """Returns a sentinel, deliberately never present in any trained
    adapter_map, if any input is missing/NaN -- `int(nan)` raises ValueError
    uncaught anywhere upstream, and a hidden test set is exactly where
    incomplete metadata (not seen anywhere in the provided training data) is
    most likely to first show up. The sentinel flows through
    apply_adapter_map's "unseen -> other" fallback and then gets dropped by
    build_study_view_table's valid_adapter_keys check, same as any other
    untrained view_key -- one series lost, not a crashed submission."""
    try:
        return f"{plane}_{int(fluid_sensitive)}_{int(fat_suppression)}"
    except (ValueError, TypeError):
        return "UNKNOWN_VIEW_KEY"


def load_series_table(series_csv_path, series_csv_cols):
    """series_csv_cols: dict with keys study_col/series_col/plane_col/
    fluid_sensitive_col/fat_suppression_col (from checkpoint cfg['series_csv'])."""
    c = series_csv_cols
    df = pd.read_csv(series_csv_path)
    required = [c["study_col"], c["series_col"], c["plane_col"], c["fluid_sensitive_col"], c["fat_suppression_col"]]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{series_csv_path} is missing expected columns {missing}")
    df = df.rename(
        columns={
            c["study_col"]: "study_id",
            c["series_col"]: "series_id",
            c["plane_col"]: "plane",
            c["fluid_sensitive_col"]: "fluid_sensitive",
            c["fat_suppression_col"]: "fat_suppression",
        }
    )
    df["view_key"] = [
        make_view_key(p, f, s) for p, f, s in zip(df["plane"], df["fluid_sensitive"], df["fat_suppression"])
    ]
    return df


def apply_adapter_map(series_df, adapter_map, default="other"):
    """view_keys unseen during training route to `default` rather than crashing
    or getting an untrained adapter."""
    unseen = set(series_df["view_key"].unique()) - set(adapter_map.keys())
    full_map = {**adapter_map, **{k: default for k in unseen}}
    return full_map


def build_study_view_table(series_df, adapter_key_for_view_key, valid_adapter_keys=None):
    """valid_adapter_keys: the trained model's actual adapter_keys (from the
    checkpoint). If given, any series routed to an adapter_key the model was
    never actually trained with is dropped (not crashed on) -- this matters
    because `apply_adapter_map`'s "other" fallback is only *safe* if an
    "other" adapter was actually trained. It sometimes isn't: if every
    view_key in the training split individually cleared the
    min_frequency_for_own_adapter threshold, the model ends up with zero
    "other" capacity at all (confirmed happening for the checkpoint this
    module was built against). A hidden test set with even one view_key
    combination the training split didn't happen to include would then hit
    a bare KeyError deep in KneeMRIModel.forward() -- dropping the series
    here instead means that study just loses one series' signal rather than
    crashing the whole submission (mirrors dicom_io.py's "a single bad slice
    must never crash a whole study" policy)."""
    dropped = 0
    table = {}
    for row in series_df.itertuples(index=False):
        adapter_key = adapter_key_for_view_key[row.view_key]
        if valid_adapter_keys is not None and adapter_key not in valid_adapter_keys:
            dropped += 1
            continue
        table.setdefault(row.study_id, {}).setdefault(adapter_key, []).append(row.series_id)
    if dropped:
        print(
            f"WARNING: {dropped} series routed to an adapter_key the model wasn't trained with "
            f"(valid: {sorted(valid_adapter_keys)}) -- dropped rather than crashing."
        )
    return table


# =============================== Dataset =====================================
# Simplified port of knee_mri/data/dataset.py's StudyDataset -- test-time only,
# no labels_df/label_sources machinery.

class TestStudyDataset(torch.utils.data.Dataset):
    def __init__(self, dicom_root, study_ids, study_view_table, max_slices, image_size, percentile_clip, mean, std):
        self.dicom_root = Path(dicom_root)
        self.study_view_table = study_view_table
        self.max_slices = max_slices
        self.image_size = image_size
        self.percentile_clip = tuple(percentile_clip)
        self.mean = tuple(mean)
        self.std = tuple(std)
        self.study_ids = [s for s in study_ids if s in self.study_view_table]

    def __len__(self):
        return len(self.study_ids)

    def _load_series(self, study_id, series_id):
        series_dir = self.dicom_root / study_id / series_id
        dicom_paths = sorted(series_dir.glob("*.dcm"))
        if not dicom_paths:
            return None
        raw_slices = load_series_slices(dicom_paths, self.max_slices)
        if not raw_slices:
            return None
        lo, hi = compute_series_percentiles(raw_slices, *self.percentile_clip)
        tensors = [slice_to_tensor(normalize_slice(s, lo, hi), self.image_size, self.mean, self.std) for s in raw_slices]
        return torch.stack(tensors, dim=0)

    def __getitem__(self, idx):
        study_id = self.study_ids[idx]
        views = self.study_view_table[study_id]
        item = {"study_id": study_id, "views": {}}
        for adapter_key, series_ids in views.items():
            series_tensors = [t for sid in series_ids if (t := self._load_series(study_id, sid)) is not None]
            if series_tensors:
                item["views"][adapter_key] = series_tensors
        return item


def collate_studies(batch):
    return list(batch)


def move_batch_to_device(batch, device):
    return [
        {**item, "views": {k: [t.to(device) for t in v] for k, v in item["views"].items()}}
        for item in batch
    ]


# ================================ Model ======================================
# Ported from knee_mri/models/{attention_pool,backbone,heads,fusion}.py.
# Gradient-checkpointing / the peft multi-adapter grad-toggle workaround are
# both training-only concerns and dropped here -- inference never calls
# backward(), so neither applies.

class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.query = nn.Parameter(torch.randn(dim) * (dim ** -0.5))

    def forward(self, h, mask=None):
        scores = (h @ self.query) / math.sqrt(self.dim)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return (attn.unsqueeze(-1) * h).sum(dim=-2)

    def pool_list(self, tensors):
        if isinstance(tensors, (list, tuple)):
            h = torch.stack(tensors, dim=0)
        else:
            h = tensors
        return self.forward(h)


class GroupHead(nn.Module):
    def __init__(self, hidden_dim, n_labels):
        super().__init__()
        mid = max(hidden_dim // 2, n_labels)
        self.net = nn.Sequential(nn.Linear(hidden_dim, mid), nn.GELU(), nn.Linear(mid, n_labels))

    def forward(self, x):
        return self.net(x)


class LoRABackbone(nn.Module):
    def __init__(self, backbone_name, hf_cache_dir, lora_r, lora_alpha, lora_dropout, lora_target_modules, adapter_keys):
        super().__init__()
        base_model = AutoModel.from_pretrained(backbone_name, cache_dir=hf_cache_dir, local_files_only=True)
        for p in base_model.parameters():
            p.requires_grad_(False)

        lora_config = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=list(lora_target_modules), bias="none",
        )
        if not adapter_keys:
            raise ValueError("adapter_keys must be non-empty")
        self.adapter_keys = list(adapter_keys)
        peft_model = get_peft_model(base_model, lora_config, adapter_name=self.adapter_keys[0])
        for key in self.adapter_keys[1:]:
            peft_model.add_adapter(key, lora_config)
        self.model = peft_model
        self.max_encode_batch = 64

    def encode(self, pixel_values, adapter_key):
        self.model.set_adapter(adapter_key)
        n = pixel_values.shape[0]
        if n <= self.max_encode_batch:
            return self.model(pixel_values=pixel_values).last_hidden_state[:, 0, :]
        chunks = [
            self.model(pixel_values=pixel_values[i : i + self.max_encode_batch]).last_hidden_state[:, 0, :]
            for i in range(0, n, self.max_encode_batch)
        ]
        return torch.cat(chunks, dim=0)


class KneeMRIModel(nn.Module):
    def __init__(self, backbone_name, hf_cache_dir, hidden_dim, lora_r, lora_alpha, lora_dropout,
                 lora_target_modules, adapter_keys, label_groups):
        super().__init__()
        self.adapter_keys = list(adapter_keys)
        self.label_groups = {g: list(labels) for g, labels in label_groups.items()}
        d = hidden_dim

        self.backbone = LoRABackbone(backbone_name, hf_cache_dir, lora_r, lora_alpha, lora_dropout, lora_target_modules, self.adapter_keys)
        self.view_queries = nn.ModuleDict({k: AttentionPool(d) for k in self.adapter_keys})
        self.group_queries = nn.ModuleDict({g: AttentionPool(d) for g in self.label_groups})
        self.heads = nn.ModuleDict({g: GroupHead(d, len(labels)) for g, labels in self.label_groups.items()})
        self.empty_study_embedding = nn.Parameter(torch.zeros(d))

    def load_trainable_state_dict(self, state_dict):
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        frozen_names = {n for n, p in self.named_parameters() if not p.requires_grad}
        unexpected_missing = [m for m in missing if m not in frozen_names]
        if unexpected_missing:
            raise RuntimeError(f"Checkpoint is missing trainable params: {unexpected_missing}")
        if unexpected:
            raise RuntimeError(f"Checkpoint has unexpected keys: {unexpected}")

    def forward(self, batch):
        device = self.empty_study_embedding.device
        flat = {k: [] for k in self.adapter_keys}
        for study_idx, item in enumerate(batch):
            for adapter_key, series_list in item["views"].items():
                for series_idx, t in enumerate(series_list):
                    flat[adapter_key].append((study_idx, series_idx, t))

        per_study_view_series = [
            {k: [None] * len(item["views"].get(k, [])) for k in item["views"]} for item in batch
        ]

        for adapter_key, entries in flat.items():
            if not entries:
                continue
            sizes = [t.shape[0] for _, _, t in entries]
            big = torch.cat([t for _, _, t in entries], dim=0).to(device)
            slice_emb = self.backbone.encode(big, adapter_key)
            splits = torch.split(slice_emb, sizes, dim=0)
            for (study_idx, series_idx, _), series_slice_emb in zip(entries, splits):
                series_emb = self.view_queries[adapter_key].pool_list(series_slice_emb)
                per_study_view_series[study_idx][adapter_key][series_idx] = series_emb

        per_study_view_embeddings = []
        for study_views in per_study_view_series:
            view_embs = {}
            for adapter_key, series_embs in study_views.items():
                view_embs[adapter_key] = self.view_queries[adapter_key].pool_list(series_embs)
            per_study_view_embeddings.append(view_embs)

        group_logits = {g: [] for g in self.label_groups}
        for view_embs in per_study_view_embeddings:
            if not view_embs:
                study_repr_default = self.empty_study_embedding
                for g in self.label_groups:
                    group_logits[g].append(self.heads[g](study_repr_default))
                continue
            V = torch.stack(list(view_embs.values()), dim=0)
            for g, query in self.group_queries.items():
                v_group = query.pool_list(V)
                group_logits[g].append(self.heads[g](v_group))

        return {g: torch.stack(logits, dim=0) for g, logits in group_logits.items()}

    def flat_logits(self, group_logits, label_order):
        by_label = {}
        for g, labels in self.label_groups.items():
            for i, lbl in enumerate(labels):
                by_label[lbl] = group_logits[g][:, i]
        return torch.stack([by_label[lbl] for lbl in label_order], dim=1)


# ============================ Orchestration ==================================
# Auto-discovery: this notebook is meant to be imported and have its inputs
# (competition data, our trained model, the wheelhouse) attached manually via
# Kaggle's "Add Input" UI, rather than pushed with a fixed kernel-metadata.json
# -- so exact /kaggle/input/<slug>/... paths aren't known ahead of time (e.g.
# Kaggle Models mount under /kaggle/input/<model-slug>/<framework>/<variation>/
# <version>/, and the version number isn't predictable). Auto-discover instead
# of hardcoding, and print what was found so a wrong/missing attachment is
# obvious rather than a bare FileNotFoundError deep in a stack trace.

def _require_one(matches, what):
    if not matches:
        raise FileNotFoundError(
            f"Could not find {what} anywhere under /kaggle/input. "
            f"Make sure it's attached via 'Add Input' in the notebook editor. "
            f"Currently mounted: {sorted(p for p in Path('/kaggle/input').glob('*'))}"
        )
    if len(matches) > 1:
        print(f"WARNING: found {len(matches)} candidates for {what}, using the first: {matches}")
    return matches[0]


def _is_competition_dir(candidate_dir):
    """Fallback heuristic for the older flat /kaggle/input/<slug>/ layout --
    checked without recursing (these files sit directly at the competition
    mount's top level)."""
    return (candidate_dir / "test_series.csv").exists() or (candidate_dir / "train_series.csv").exists()


def _non_competition_search_roots():
    """Directories to search for our own artifacts (checkpoint/wheelhouse/
    HF cache), deliberately excluding wherever the competition data lives.

    The competition mount is ~570GB / ~820,000 files; naively rglob-ing all
    of /kaggle/input walks that entire tree before returning anything -- even
    to find a few small wheelhouse files -- and looks like a hang (confirmed
    in practice). Two input layouts have been observed:
      - Newer, type-namespaced: /kaggle/input/{competitions,datasets,models}/...
        -- here we just exclude the whole "competitions" subtree by name, no
        heuristic needed.
      - Older, flat: /kaggle/input/<slug>/... for everything, competition
        included -- here we fall back to sniffing each top-level dir for
        test_series.csv/train_series.csv sitting directly inside it.
    """
    base = Path("/kaggle/input")
    if (base / "competitions").is_dir():
        return [d for d in base.iterdir() if d.is_dir() and d.name != "competitions"]
    return [d for d in base.iterdir() if d.is_dir() and not _is_competition_dir(d)]


def find_checkpoint():
    matches = sorted(
        p for d in _non_competition_search_roots() for p in d.rglob("*.pt")
    )
    path = _require_one(matches, "the trained checkpoint (*.pt)")
    print(f"Using checkpoint: {path}")
    return path


def find_hf_cache_root():
    """Returns the directory that should be passed as cache_dir to
    AutoModel.from_pretrained -- the parent of the HF-convention
    `models--<org>--<name>` folder, not that folder itself."""
    matches = sorted(
        p for d in _non_competition_search_roots() for p in d.rglob("models--*--*/snapshots/*/model.safetensors")
    )
    snapshot_file = _require_one(matches, "the DINOv2 HF cache (model.safetensors under a models--org--name/ tree)")
    # snapshot_file = <cache_root>/models--org--name/snapshots/<rev>/model.safetensors
    cache_root = snapshot_file.parents[3]
    print(f"Using HF cache root: {cache_root}")
    return cache_root


def find_wheelhouse_dir():
    matches = sorted({p.parent for d in _non_competition_search_roots() for p in d.rglob("pylibjpeg*.whl")})
    path = _require_one(matches, "the pylibjpeg/gdcm wheelhouse (pylibjpeg*.whl)")
    print(f"Using wheelhouse: {path}")
    return path


def find_competition_dir():
    base = Path("/kaggle/input")
    comp_root = base / "competitions"
    if comp_root.is_dir():
        matches = sorted(d for d in comp_root.iterdir() if d.is_dir())
    else:
        # Older flat layout fallback -- see _non_competition_search_roots.
        matches = sorted(d for d in base.iterdir() if d.is_dir() and _is_competition_dir(d))
    path = _require_one(matches, "the competition data dir (checked /kaggle/input/competitions/* and, as a fallback, top-level dirs containing test_series.csv/train_series.csv)")
    print(f"Using competition data dir: {path}")
    return path


def load_model_from_checkpoint(ckpt_path, hf_cache_dir, device):
    """ckpt_path: path to best.pt. hf_cache_dir: local, pre-populated HF cache
    (internet is disabled during scoring -- see the wheelhouse/cache datasets
    this notebook attaches)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]  # plain nested dict -- see module docstring

    labels_by_group = ckpt["label_groups"]
    label_order = [lbl for g in cfg["labels"]["groups"] for lbl in cfg["labels"]["groups"][g]]

    model = KneeMRIModel(
        backbone_name=cfg["backbone"]["name"],
        hf_cache_dir=hf_cache_dir,
        hidden_dim=cfg["backbone"]["hidden_dim"],
        lora_r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        lora_target_modules=cfg["lora"]["target_modules"],
        adapter_keys=ckpt["adapter_keys"],
        label_groups=labels_by_group,
    ).to(device)
    model.load_trainable_state_dict({k: v.to(device) for k, v in ckpt["trainable_state_dict"].items()})
    model.eval()
    return model, cfg, ckpt["adapter_map"], label_order


@torch.no_grad()
def run_inference(model, dataloader, label_order, device):
    study_ids, all_probs = [], []
    for batch in dataloader:
        device_batch = move_batch_to_device(batch, device)
        out = model(device_batch)
        flat_logits = model.flat_logits(out, label_order)
        probs = torch.sigmoid(flat_logits).cpu().numpy()
        for i, item in enumerate(batch):
            study_ids.append(item["study_id"])
            all_probs.append(probs[i])
    return study_ids, all_probs


def pick_device():
    """torch.cuda.is_available() can return True while every actual CUDA
    kernel launch still fails (observed on Kaggle's default P100: driver
    reports the device fine, but the pre-installed PyTorch build's compiled
    kernels don't cover its sm_60 compute capability, so `is_available()`
    passes yet a real op raises `no kernel image is available for
    execution`). Only trust CUDA after a real op actually succeeds on it."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        (torch.zeros(2, 2, device="cuda") @ torch.zeros(2, 2, device="cuda")).cpu()
        return torch.device("cuda")
    except Exception:
        return torch.device("cpu")


def predict_to_submission(
    checkpoint_path=None, hf_cache_dir=None, test_dir=None, test_series_csv_name="test_series.csv",
    sample_submission_name="sample_submission.csv", test_dicom_root_name="test_series",
    output_path="submission.csv", batch_size=4,
):
    """End-to-end: load checkpoint -> load test set -> run inference -> write submission.csv.
    checkpoint_path/hf_cache_dir/test_dir default to auto-discovery under
    /kaggle/input (see find_checkpoint/find_hf_cache_root/find_competition_dir
    above) -- pass explicit paths only if auto-discovery picks the wrong one
    (e.g. multiple *.pt files attached).
    test_dir: directory containing <test_series_csv_name>, <sample_submission_name>,
        and <test_dicom_root_name>/<StudyUID>/<SeriesUID>/*.dcm (Kaggle's competition
        input mount, e.g. /kaggle/input/rsna-knee-abnormality-detection).
    """
    checkpoint_path = checkpoint_path or find_checkpoint()
    hf_cache_dir = hf_cache_dir or find_hf_cache_root()
    test_dir = Path(test_dir) if test_dir else find_competition_dir()

    device = pick_device()
    print(f"Device: {device}")
    model, cfg, adapter_map, label_order = load_model_from_checkpoint(checkpoint_path, hf_cache_dir, device)

    series_df = load_series_table(test_dir / test_series_csv_name, cfg["series_csv"])
    full_adapter_map = apply_adapter_map(series_df, adapter_map)
    study_view_table = build_study_view_table(series_df, full_adapter_map, valid_adapter_keys=set(model.adapter_keys))

    sample_submission = pd.read_csv(test_dir / sample_submission_name)
    study_col = cfg["labels"]["study_col"]

    ds = TestStudyDataset(
        dicom_root=test_dir / test_dicom_root_name,
        study_ids=sample_submission[study_col].tolist(),
        study_view_table=study_view_table,
        max_slices=cfg["slices"]["max_slices_per_series"],
        image_size=cfg["slices"]["image_size"],
        percentile_clip=cfg["slices"]["percentile_clip"],
        mean=cfg["slices"]["imagenet_mean"],
        std=cfg["slices"]["imagenet_std"],
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_studies)

    result_study_ids, probs = run_inference(model, dl, label_order, device)
    pred_df = pd.DataFrame(probs, columns=label_order)
    pred_df.insert(0, study_col, result_study_ids)

    # Reindex to sample_submission's exact study order/columns; any study
    # TestStudyDataset silently dropped (no series at all) gets the neutral
    # 0.5 default rather than a missing row -- a submission with missing rows
    # scores zero, a neutral prediction does not.
    submission = sample_submission[[study_col]].merge(pred_df, on=study_col, how="left")
    missing_mask = submission[label_order[0]].isna()
    if missing_mask.any():
        default_lookup = sample_submission.set_index(study_col)[label_order]
        missing_study_ids = submission.loc[missing_mask, study_col].values
        submission.loc[missing_mask, label_order] = default_lookup.loc[missing_study_ids].values

    submission = submission[[study_col] + label_order]
    submission.to_csv(output_path, index=False)
    return submission
