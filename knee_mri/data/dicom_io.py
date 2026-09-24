"""Robust DICOM decode + MRI-appropriate normalization.

Multiple transfer syntaxes are in play across sites (uncompressed Explicit/
Implicit VR LE, JPEG Lossless, JPEG 2000). pydicom dispatches to pylibjpeg /
gdcm plugins for the compressed ones as long as they're importable -- we
import them here purely for their side-effecting registration, and to fail
loudly at startup rather than per-slice if a plugin is missing.
"""
import re

import numpy as np
import pydicom
from pydicom.pixels import apply_voi_lut

from knee_mri.utils.logging import get_logger

try:
    import pylibjpeg  # noqa: F401
    import gdcm  # noqa: F401
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "pylibjpeg and/or python-gdcm are not installed -- some DICOM "
        "transfer syntaxes (JPEG Lossless, JPEG2000) will fail to decode. "
        "Install with: pip install pylibjpeg pylibjpeg-libjpeg "
        "pylibjpeg-openjpeg python-gdcm"
    ) from e

log = get_logger(__name__)


def read_dicom_pixel_array(path):
    """Returns a 2D float32 array in native pixel units, or None on decode failure.

    A single bad slice must never crash a whole-study read -- a code
    competition submission that raises on one malformed DICOM scores zero.
    """
    try:
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim != 2:
            # Some series pack multiple frames in one file; take the first.
            arr = arr[0] if arr.ndim == 3 else arr.reshape(arr.shape[-2:])
        try:
            arr = apply_voi_lut(arr, ds).astype(np.float32)
        except Exception:
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            arr = arr * slope + intercept
        if not np.isfinite(arr).all():
            # apply_voi_lut / rescale can silently produce NaN/Inf on
            # malformed VOI LUT metadata without raising -- a decode
            # "succeeding" into non-finite pixels is just as fatal downstream
            # (silently corrupts the whole model via one bad slice) as an
            # outright decode failure, so treat it the same way.
            log.warning("DICOM %s decoded to non-finite pixel values -- skipping slice", path)
            return None
        return arr
    except Exception as e:
        log.warning("Failed to decode DICOM %s: %s -- skipping slice", path, e)
        return None


def _natural_sort_key(path):
    """Numeric-aware filename order ("2.dcm" < "10.dcm", and UID-style names
    compare component-by-component numerically). Plain string sort put
    "10.dcm" before "2.dcm", so the uniform subsample below wasn't actually
    uniform across the anatomy. Filename-only, so no extra DICOM reads."""
    name = getattr(path, "name", str(path))
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def load_series_slices(dicom_paths, max_slices):
    """Decode every slice in a series, uniformly subsampling if it exceeds
    max_slices. Uniform subsampling (not first-N) avoids biasing toward one
    end of the anatomy when a series runs long.

    Returns list[np.ndarray] (2D float32 arrays), possibly shorter than
    len(dicom_paths) if some slices failed to decode.
    """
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
    """Percentile bounds computed over ALL pixels in the series (not per-slice) --
    a per-series scale is right for MRI, which has no fixed HU-like scale.
    """
    stacked = np.concatenate([s.reshape(-1) for s in slices])
    lo, hi = np.percentile(stacked, [low, high])
    if hi <= lo:
        hi = lo + 1e-6
    return float(lo), float(hi)


def normalize_slice(arr, lo, hi):
    """Percentile-clip then rescale to [0, 1]."""
    arr = np.clip(arr, lo, hi)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


# Preprocessing is split in two so the /data slice cache (scripts/build_slice_cache.py)
# stores exactly the intermediate the live pipeline computes -- the cache holds
# series_to_array()'s output, and both paths finish with array_to_model_input().


def resize_slice(arr01, image_size):
    """[0,1] 2D array -> (image_size, image_size) float32 tensor, bilinear."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(arr01).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    return F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)[0, 0]


def series_to_array(raw_slices, image_size, percentile_clip):
    """Decoded slices (native units) -> (S, image_size, image_size) float32
    tensor in [0,1]: per-series percentile clip, rescale, resize."""
    import torch

    lo, hi = compute_series_percentiles(raw_slices, *percentile_clip)
    return torch.stack([resize_slice(normalize_slice(s, lo, hi), image_size) for s in raw_slices], dim=0)


def array_to_model_input(arr, mean, std):
    """(S, H, W) [0,1] tensor -> (S, 3, H, W): replicated to 3 channels and
    ImageNet-normalized to match FM pretraining."""
    import torch

    t = arr.float().unsqueeze(1).repeat(1, 3, 1, 1)
    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    return (t - mean_t) / std_t


def slice_to_tensor(arr01, image_size, mean, std):
    """[0,1] 2D array -> normalized (3, image_size, image_size) float32 tensor.
    Kept for the standalone Kaggle port, which inlines this exact math."""
    return array_to_model_input(resize_slice(arr01, image_size).unsqueeze(0), mean, std)[0]
