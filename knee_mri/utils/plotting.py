"""Matplotlib plots generated from train.py's per-epoch metrics history.
Kept separate from train.py so plot regeneration (e.g. from a saved
metrics_history.json, without re-running training) is a one-liner.
"""
import matplotlib

matplotlib.use("Agg")  # headless: SLURM compute nodes have no display
import matplotlib.pyplot as plt


def plot_training_curves(history, out_dir):
    """history: list of per-epoch dicts with at least epoch/train_loss/val_macro_auc keys."""
    epochs = [h["epoch"] for h in history]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, [h["train_loss"] for h in history], color="tab:blue", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_macro_auc"] for h in history], color="tab:orange", label="val macro AUC")
    ax2.set_ylabel("val macro AUC", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    best_epoch = max(history, key=lambda h: h["val_macro_auc"])["epoch"]
    ax2.axvline(best_epoch, color="gray", linestyle="--", alpha=0.5, label=f"best epoch ({best_epoch})")

    fig.suptitle("Training loss and validation macro AUC")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_per_label_auc_history(history, labels, out_dir):
    """One line per label across epochs -- shows which conditions are/aren't learning."""
    fig, ax = plt.subplots(figsize=(9, 6))
    epochs = [h["epoch"] for h in history]
    for lbl in labels:
        vals = [h["per_label_auc"].get(lbl, float("nan")) for h in history]
        ax.plot(epochs, vals, marker="o", markersize=3, label=lbl)
    ax.set_xlabel("epoch")
    ax.set_ylabel("AUC")
    ax.set_title("Per-label validation AUC by epoch")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "per_label_auc_history.png", dpi=150)
    plt.close(fig)


def plot_per_label_auc_bar(per_label_auc, out_dir, title="Per-label AUC (best epoch)", filename="per_label_auc_bar.png"):
    labels = list(per_label_auc.keys())
    values = [per_label_auc[lbl] for lbl in labels]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color="tab:blue")
    for bar, v in zip(bars, values):
        if v == v:  # not NaN
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="chance")
    ax.set_ylabel("AUC")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)
