"""Config loading: YAML + OmegaConf interpolation (e.g. ${paths.data_root})."""
from pathlib import Path

from omegaconf import OmegaConf


def load_config(path):
    cfg = OmegaConf.load(path)
    OmegaConf.resolve(cfg)
    return cfg


def load_config_with_overrides(path, overrides=None):
    """overrides: list of "key.subkey=value" dotlist strings (e.g. CLI args)."""
    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def label_names(cfg):
    """Flat list of all 12 label names in group order, matching head output order."""
    names = []
    for group_labels in cfg.labels.groups.values():
        names.extend(list(group_labels))
    return names


def label_groups(cfg):
    """dict[group_name] -> list[label_name], preserving config order."""
    return {g: list(labels) for g, labels in cfg.labels.groups.items()}


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
