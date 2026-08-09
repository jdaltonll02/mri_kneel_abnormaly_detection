"""Thin wandb wrapper so training/eval code never checks `if wandb` itself."""
import logging
import sys

import wandb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)


def get_logger(name):
    return logging.getLogger(name)


class WandbRun:
    """No-ops cleanly when cfg.wandb.mode == 'disabled' (e.g. quick sanity runs)."""

    def __init__(self, cfg, job_type, run_name=None, extra_config=None):
        import os

        self.mode = cfg.wandb.mode
        wandb_dir = os.path.join(cfg.paths.data_root, "wandb")
        os.makedirs(wandb_dir, exist_ok=True)
        self._run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            job_type=job_type,
            name=run_name,
            mode=self.mode,
            dir=wandb_dir,
            config={**_flatten_cfg(cfg), **(extra_config or {})},
        )

    def log(self, metrics, step=None):
        self._run.log(metrics, step=step)

    def summary_update(self, d):
        for k, v in d.items():
            self._run.summary[k] = v

    def finish(self):
        self._run.finish()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.finish()


def _flatten_cfg(cfg):
    from omegaconf import OmegaConf

    return OmegaConf.to_container(cfg, resolve=True)
