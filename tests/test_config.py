from knee_mri.utils.config import DEFAULT_CONFIG_PATH, label_groups, label_names, load_config


def test_label_names_flat_matches_groups():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    flat = label_names(cfg)
    groups = label_groups(cfg)
    assert len(flat) == 12
    assert len(set(flat)) == 12
    assert flat == [lbl for labels in groups.values() for lbl in labels]


def test_paths_resolve_under_data_root():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg.paths.raw_dir.startswith(cfg.paths.data_root)
    assert cfg.paths.checkpoint_dir.startswith(cfg.paths.persist_root)
    assert cfg.paths.results_dir.startswith(cfg.paths.persist_root)
