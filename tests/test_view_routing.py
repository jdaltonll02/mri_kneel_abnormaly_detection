import pandas as pd
import pytest

from knee_mri.data.view_routing import (
    apply_adapter_map,
    build_study_view_table,
    make_view_key,
    resolve_adapter_groups,
    view_key_frequency_table,
)
from knee_mri.utils.config import DEFAULT_CONFIG_PATH, load_config_with_overrides


@pytest.fixture
def cfg():
    return load_config_with_overrides(str(DEFAULT_CONFIG_PATH), ["view_routing.min_frequency_for_own_adapter=0.6"])


def _series_df():
    rows = [
        # study A: two Sagittal_1_0 series (frequent view_key), one Coronal_0_0 (rare)
        {"study_id": "A", "series_id": "s1", "view_key": make_view_key("Sagittal", 1, 0)},
        {"study_id": "A", "series_id": "s2", "view_key": make_view_key("Sagittal", 1, 0)},
        {"study_id": "A", "series_id": "s3", "view_key": make_view_key("Coronal", 0, 0)},
        # study B: one Sagittal_1_0 series
        {"study_id": "B", "series_id": "s4", "view_key": make_view_key("Sagittal", 1, 0)},
    ]
    return pd.DataFrame(rows)


def test_view_key_frequency_table_counts_studies_not_series():
    df = _series_df()
    freq = view_key_frequency_table(df)
    # Sagittal_1_0 appears in both studies -> 1.0; Coronal_0_0 in one of two -> 0.5
    assert freq[make_view_key("Sagittal", 1, 0)] == 1.0
    assert freq[make_view_key("Coronal", 0, 0)] == 0.5


def test_resolve_adapter_groups_routes_rare_keys_to_other(cfg):
    df = _series_df()
    mapping, freq = resolve_adapter_groups(df, cfg)
    assert mapping[make_view_key("Sagittal", 1, 0)] == make_view_key("Sagittal", 1, 0)
    assert mapping[make_view_key("Coronal", 0, 0)] == "other"


def test_build_study_view_table_groups_multiple_series_under_one_adapter_key(cfg):
    df = _series_df()
    mapping, _ = resolve_adapter_groups(df, cfg)
    table = build_study_view_table(df, mapping)
    assert set(table["A"][make_view_key("Sagittal", 1, 0)]) == {"s1", "s2"}
    assert table["A"]["other"] == ["s3"]
    assert table["B"][make_view_key("Sagittal", 1, 0)] == ["s4"]


def test_apply_adapter_map_routes_unseen_view_key_to_other():
    train_map = {make_view_key("Sagittal", 1, 0): make_view_key("Sagittal", 1, 0)}
    test_df = pd.DataFrame({"view_key": [make_view_key("Sagittal", 1, 0), make_view_key("Axial", 1, 1)]})
    full_map = apply_adapter_map(test_df, train_map)
    assert full_map[make_view_key("Sagittal", 1, 0)] == make_view_key("Sagittal", 1, 0)
    assert full_map[make_view_key("Axial", 1, 1)] == "other"
