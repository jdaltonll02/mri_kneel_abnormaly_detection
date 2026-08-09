"""Generates a small, realistic-shaped fake dataset (DICOMs + CSVs) so the data
and model layers can be built and sanity-checked before real Kaggle data is
available. NOT used for anything resembling real training -- purely a
pipeline-correctness fixture.

Mirrors the schema in configs/base.yaml: train.csv, train_series.csv,
sample_submission.csv, and <cfg.paths.dicom_root>/<StudyUID>/<SeriesUID>/*.dcm
(real data names this directory "train_series", matching the CSV -- no
collision since one's a file with a .csv extension).
Roughly 1 in 6 series is written RLE-Lossless-compressed (pydicom has a
built-in encoder, no extra plugin needed) so the multi-transfer-syntax decode
path in dicom_io.py is actually exercised; the rest are uncompressed Explicit
VR Little Endian.
"""
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, RLELossless, generate_uid

from knee_mri.utils.config import label_names
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)

PLANES = ["Sagittal", "Coronal", "Axial"]


def _make_uid():
    return generate_uid()


def _write_dicom(path, pixel_array, study_uid, series_uid, sop_uid, instance_number, compressed):
    from pydicom.pixels.encoders import RLELosslessEncoder

    transfer_syntax = RLELossless if compressed else ExplicitVRLittleEndian
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = transfer_syntax

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = pydicom.uid.MRImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.SeriesInstanceUID = series_uid
    ds.StudyInstanceUID = study_uid
    ds.Modality = "MR"
    ds.InstanceNumber = instance_number
    ds.Rows, ds.Columns = pixel_array.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0

    if compressed:
        from pydicom.encaps import encapsulate

        frame = RLELosslessEncoder.encode(
            pixel_array.astype(np.uint16), rows=ds.Rows, columns=ds.Columns,
            samples_per_pixel=1, bits_allocated=16, bits_stored=16,
            pixel_representation=0, photometric_interpretation="MONOCHROME2",
            number_of_frames=1,
        )
        ds.PixelData = encapsulate([frame])
        ds["PixelData"].is_undefined_length = True
    else:
        ds.PixelData = pixel_array.astype(np.uint16).tobytes()

    ds.save_as(path, enforce_file_format=True, little_endian=True, implicit_vr=False)


def _synthetic_slice(h, w, rng, base_intensity):
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2 + rng.normal(0, 5), w / 2 + rng.normal(0, 5)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    blob = np.clip(1500 - r * (10 + rng.normal(0, 2)), 0, None)
    noise = rng.normal(0, 40, size=(h, w))
    return np.clip(base_intensity + blob + noise, 0, 4095)


def generate_synthetic_dataset(
    out_dir,
    n_studies=40,
    n_gold_labeled=25,
    slices_per_series_range=(12, 40),
    image_hw=(96, 96),
    seed=0,
):
    """Writes train.csv, train_series.csv, sample_submission.csv, and DICOMs
    under out_dir/<cfg.paths.dicom_root>/. Returns the three DataFrames.
    """
    from knee_mri.utils.config import load_config, DEFAULT_CONFIG_PATH

    cfg = load_config(DEFAULT_CONFIG_PATH)
    labels = label_names(cfg)

    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_root = out_dir / cfg.paths.dicom_root

    series_rows = []
    label_rows = []
    reports = []

    for i in range(n_studies):
        study_uid = _make_uid()
        study_dir = images_root / study_uid

        # Each study gets a random subset of view_keys (missing views are the norm,
        # not the exception -- this exercises the masked-attention path in fusion.py).
        n_views = rng.integers(3, 8)
        chosen = rng.choice(
            [(p, fs, fss) for p in PLANES for fs in (0, 1) for fss in (0, 1)],
            size=min(n_views, 12),
            replace=False,
        )
        for plane, fluid_sensitive, fat_suppression in chosen:
            n_series_for_view = 1 if rng.random() > 0.15 else 2
            for _ in range(n_series_for_view):
                series_uid = _make_uid()
                series_dir = study_dir / series_uid
                series_dir.mkdir(parents=True, exist_ok=True)
                n_slices = int(rng.integers(*slices_per_series_range))
                compressed = rng.random() < (1 / 6)
                base_intensity = rng.uniform(200, 800)
                for s in range(n_slices):
                    arr = _synthetic_slice(*image_hw, rng, base_intensity)
                    sop_uid = _make_uid()
                    _write_dicom(
                        series_dir / f"{s:04d}.dcm", arr, study_uid, series_uid, sop_uid, s + 1, compressed,
                    )
                series_rows.append(
                    {
                        "StudyInstanceUID": study_uid,
                        "SeriesInstanceUID": series_uid,
                        "Anatomical_Plane": plane,
                        "Fluid_Sensitive": int(fluid_sensitive),
                        "Fat_Suppression": int(fat_suppression),
                    }
                )

        is_gold = i < n_gold_labeled
        row = {"StudyInstanceUID": study_uid}
        present_findings = []
        for lbl in labels:
            if is_gold:
                base_rate = 0.12 if lbl in ("Fracture", "Bakers_Cyst") else 0.30
                val = int(rng.random() < base_rate)
                row[lbl] = val
                if val:
                    present_findings.append(lbl.replace("_", " "))
            else:
                row[lbl] = np.nan
        if is_gold:
            label_rows.append(row)

        if present_findings:
            report = (
                "FINDINGS: There is evidence of "
                + ", ".join(present_findings)
                + ". IMPRESSION: Abnormal study, see findings above."
            )
        else:
            report = "FINDINGS: No acute abnormality. IMPRESSION: Normal knee MRI."
        reports.append({"StudyInstanceUID": study_uid, "Report": report})

    series_df = pd.DataFrame(series_rows)
    train_df = pd.DataFrame(label_rows)
    reports_df = pd.DataFrame(reports)
    train_df = train_df.merge(reports_df, on="StudyInstanceUID", how="left")

    all_study_ids = series_df["StudyInstanceUID"].unique()
    sample_submission_df = pd.DataFrame({"StudyInstanceUID": all_study_ids})
    for lbl in labels:
        sample_submission_df[lbl] = 0.5

    series_df.to_csv(out_dir / "train_series.csv", index=False)
    train_df.to_csv(out_dir / "train.csv", index=False)
    sample_submission_df.to_csv(out_dir / "sample_submission.csv", index=False)
    reports_df.to_csv(out_dir / "all_reports.csv", index=False)

    log.info(
        "Generated synthetic dataset at %s: %d studies (%d gold-labeled), %d series",
        out_dir, n_studies, n_gold_labeled, len(series_df),
    )
    return train_df, series_df, sample_submission_df
