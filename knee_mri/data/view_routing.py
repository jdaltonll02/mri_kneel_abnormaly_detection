"""Builds the per-study {view_key: [SeriesInstanceUID, ...]} routing table from
train_series.csv, and decides which view_keys are frequent enough to earn
their own LoRA adapter + attention query vs. falling into a shared "other" bucket.
"""
from collections import Counter, defaultdict

import pandas as pd

from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


UNKNOWN_VIEW_KEY = "UNKNOWN_VIEW_KEY"


def make_view_key(plane, fluid_sensitive, fat_suppression):
    """Missing/NaN metadata (int(nan) raises) gets a sentinel that's never in a
    trained adapter_map, so it takes apply_adapter_map's unseen-view_key path
    instead of crashing a whole inference run."""
    try:
        return f"{plane}_{int(fluid_sensitive)}_{int(fat_suppression)}"
    except (ValueError, TypeError):
        return UNKNOWN_VIEW_KEY


def load_series_table(series_csv_path, cfg):
    c = cfg.series_csv
    df = pd.read_csv(series_csv_path)
    required = [c.study_col, c.series_col, c.plane_col, c.fluid_sensitive_col, c.fat_suppression_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"train_series.csv at {series_csv_path} is missing expected columns "
            f"{missing}. Update configs/base.yaml `series_csv` to match the real "
            f"header, or regenerate synthetic data with knee_mri.data.synthetic."
        )
    df = df.rename(
        columns={
            c.study_col: "study_id",
            c.series_col: "series_id",
            c.plane_col: "plane",
            c.fluid_sensitive_col: "fluid_sensitive",
            c.fat_suppression_col: "fat_suppression",
        }
    )
    unknown_planes = set(df["plane"].unique()) - set(cfg.view_routing.planes)
    if unknown_planes:
        log.warning(
            "train_series.csv contains Anatomical_Plane values not listed in "
            "configs/base.yaml view_routing.planes: %s -- these series will "
            "still get a view_key, but confirm this isn't a data-quality issue.",
            unknown_planes,
        )
    df["view_key"] = [
        make_view_key(p, f, s) for p, f, s in zip(df["plane"], df["fluid_sensitive"], df["fat_suppression"])
    ]
    return df


def view_key_frequency_table(series_df):
    """Fraction of STUDIES (not series) that contain at least one series of each
    view_key -- this is the number that should drive the adapter-grouping
    decision, since a view_key present in every series of one study but no
    other studies shouldn't get its own adapter.
    """
    n_studies = series_df["study_id"].nunique()
    per_study_keys = series_df.groupby("study_id")["view_key"].apply(lambda s: set(s))
    counts = Counter()
    for keys in per_study_keys:
        for k in keys:
            counts[k] += 1
    freq = {k: v / n_studies for k, v in counts.items()}
    return dict(sorted(freq.items(), key=lambda kv: -kv[1]))


def resolve_adapter_groups(series_df, cfg):
    """Decide which view_keys get their own LoRA adapter / attention query.
    Infrequent view_keys collapse into a single shared "other" bucket -- this
    keeps the adapter count matched to what actually occurs, per the
    architecture spec's instruction not to hardcode 12 groups.

    Returns (adapter_key_for_view_key: dict[str,str], frequency_table: dict[str,float])
    """
    freq = view_key_frequency_table(series_df)
    threshold = cfg.view_routing.min_frequency_for_own_adapter
    mapping = {}
    for view_key, f in freq.items():
        mapping[view_key] = view_key if f >= threshold else "other"
    n_own = len(set(mapping.values()) - {"other"})
    log.info(
        "view_key frequency table: %s | %d view_keys get their own adapter, "
        "rest route to 'other' (threshold=%.3f)",
        freq,
        n_own,
        threshold,
    )
    return mapping, freq


def apply_adapter_map(series_df, adapter_map, default="other", valid_adapter_keys=None):
    """Routes a (potentially new, e.g. test-time) series_df through an
    adapter_map fit at train time. view_keys unseen during training fall back
    to `default` rather than getting a fresh (untrained) adapter/query.

    valid_adapter_keys: the model's actual adapter vocabulary. The "other"
    fallback only exists if some training view_key fell below
    min_frequency_for_own_adapter -- when every one cleared it, there is no
    "other" adapter, and routing to it would KeyError inside
    KneeMRIModel.forward(). In that case unseen view_keys map to None and
    build_study_view_table drops those series instead.
    """
    unseen = set(series_df["view_key"].unique()) - set(adapter_map.keys())
    if unseen and valid_adapter_keys is not None and default not in valid_adapter_keys:
        log.warning(
            "%d view_key(s) not seen during training and the model has no '%s' adapter -- "
            "dropping those series: %s", len(unseen), default, unseen,
        )
        default = None
    elif unseen:
        log.warning(
            "%d view_key(s) not seen during training, routing to '%s': %s", len(unseen), default, unseen
        )
    full_map = {**adapter_map, **{k: default for k in unseen}}
    return full_map


def build_study_view_table(series_df, adapter_key_for_view_key):
    """dict[study_id] -> dict[adapter_key] -> list[series_id]

    A study can have multiple series under the same adapter_key (e.g. two
    sagittal fluid-sensitive acquisitions); they get pooled together at the
    series->view-type stage. A missing view_key simply never appears in a
    study's dict -- handled by masking in fusion.py, not imputation.
    """
    table = defaultdict(lambda: defaultdict(list))
    for row in series_df.itertuples(index=False):
        adapter_key = adapter_key_for_view_key[row.view_key]
        if adapter_key is None:  # unroutable, see apply_adapter_map
            continue
        table[row.study_id][adapter_key].append(row.series_id)
    return {study: dict(views) for study, views in table.items()}
