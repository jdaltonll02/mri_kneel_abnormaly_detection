"""Validates the LLM weak labeler against the gold-labeled subset before
trusting it for the unlabeled majority, per label -- some conditions (e.g.
explicit Fracture mentions) transfer well from report text, others (e.g.
underreported Synovitis) may not. Only labels clearing `agreement_f1_threshold`
get their weak labels fed into training; the rest stay gold-only.

Also provides merge_weak_labels(), which builds the final training labels_df
with an explicit `{label}__source` column per (study, label) pair -- consumed
directly by data.dataset.StudyDataset.
"""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd

from knee_mri.utils.config import DEFAULT_CONFIG_PATH, label_names, load_config_with_overrides
from knee_mri.utils.logging import get_logger
from knee_mri.weak_labels.llm_labeler import label_reports

log = get_logger(__name__)


def compute_agreement(gold_df, weak_df, labels, study_col):
    """Per-label accuracy / precision / recall / F1 of weak vs. gold, restricted
    to studies where both a gold value and a (non-null) weak prediction exist.
    Uncertain (-1) weak predictions never count as correct -- a report the
    labeler couldn't decide on shouldn't get credit for guessing right.
    """
    merged = gold_df[[study_col] + labels].merge(
        weak_df[[study_col] + labels], on=study_col, suffixes=("_gold", "_weak")
    )
    table = {}
    for lbl in labels:
        gold = merged[f"{lbl}_gold"]
        weak = merged[f"{lbl}_weak"]
        valid = gold.notna() & weak.notna()
        g, w = gold[valid], weak[valid]
        n = len(g)
        if n == 0:
            table[lbl] = {"n": 0, "accuracy": float("nan"), "precision": float("nan"),
                          "recall": float("nan"), "f1": float("nan")}
            continue

        accuracy = float((g == w).mean())
        tp = int(((w == 1) & (g == 1)).sum())
        fp = int(((w == 1) & (g == 0)).sum())
        fn = int(((w != 1) & (g == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision == precision and recall == recall and (precision + recall) > 0
            else float("nan")
        )
        table[lbl] = {"n": n, "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}
    return table


def passing_labels(agreement_table, threshold):
    passing = [lbl for lbl, m in agreement_table.items() if m["f1"] == m["f1"] and m["f1"] >= threshold]
    failing = [lbl for lbl in agreement_table if lbl not in passing]
    log.info("Labels clearing F1 >= %.2f (weak labels usable): %s", threshold, passing)
    log.info("Labels NOT clearing the bar (gold-only): %s", failing)
    return passing


def merge_weak_labels(gold_df, weak_df, passing_labels_list, all_labels, study_col):
    """Builds the training labels_df: gold value + source='gold' where a gold
    label exists; weak value + source='weak' where the label passed validation
    and the weak prediction is a decided 1/0 (not -1 uncertain); else NaN +
    source='missing'. A study can be gold for one label and weak for another.
    """
    all_study_ids = sorted(set(gold_df[study_col]) | set(weak_df[study_col]))
    gold_indexed = gold_df.set_index(study_col)
    weak_indexed = weak_df.set_index(study_col)

    rows = []
    for study_id in all_study_ids:
        row = {study_col: study_id}
        for lbl in all_labels:
            gold_val = gold_indexed.loc[study_id, lbl] if study_id in gold_indexed.index else np.nan
            if pd.notna(gold_val):
                row[lbl] = gold_val
                row[f"{lbl}__source"] = "gold"
                continue

            weak_val = weak_indexed.loc[study_id, lbl] if study_id in weak_indexed.index else np.nan
            if lbl in passing_labels_list and pd.notna(weak_val) and weak_val in (0, 1):
                row[lbl] = weak_val
                row[f"{lbl}__source"] = "weak"
            else:
                row[lbl] = np.nan
                row[f"{lbl}__source"] = "missing"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--gold-csv", required=True, help="train.csv: gold labels + Report column")
    parser.add_argument("--unlabeled-reports-csv", default=None,
                         help="Reports for studies without gold labels (e.g. all_reports.csv minus gold studies)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cfg = load_config_with_overrides(args.config)
    study_col = cfg.labels.study_col
    report_col = cfg.labels.report_col
    labels = label_names(cfg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gold_df = pd.read_csv(args.gold_csv)

    log.info("Running weak labeler on %d gold-labeled reports for validation...", len(gold_df))
    # Per-stage JSONL caches in output_dir: a preempted/requeued job resumes
    # instead of re-paying for every call (see label_reports).
    weak_on_gold = asyncio.run(
        label_reports(gold_df.dropna(subset=[report_col]), cfg, study_col, report_col,
                      cache_path=output_dir / "weak_on_gold.partial.jsonl")
    )

    agreement_table = compute_agreement(gold_df, weak_on_gold, labels, study_col)
    log.info("Agreement table:\n%s", json.dumps(agreement_table, indent=2))
    with open(output_dir / "weak_label_agreement.json", "w") as f:
        json.dump(agreement_table, f, indent=2)

    passing = passing_labels(agreement_table, cfg.weak_labels.agreement_f1_threshold)

    if args.unlabeled_reports_csv:
        unlabeled_df = pd.read_csv(args.unlabeled_reports_csv)
        unlabeled_df = unlabeled_df[~unlabeled_df[study_col].isin(gold_df[study_col])]
        log.info("Running weak labeler on %d unlabeled reports...", len(unlabeled_df))
        weak_on_unlabeled = asyncio.run(
            label_reports(unlabeled_df.dropna(subset=[report_col]), cfg, study_col, report_col,
                          cache_path=output_dir / "weak_on_unlabeled.partial.jsonl")
        )
        weak_df = pd.concat([weak_on_gold, weak_on_unlabeled], ignore_index=True)
    else:
        weak_df = weak_on_gold

    merged = merge_weak_labels(gold_df, weak_df, passing, labels, study_col)
    merged_path = output_dir / "labels_with_weak.csv"
    merged.to_csv(merged_path, index=False)
    log.info("Wrote merged gold+weak training labels to %s (%d studies)", merged_path, len(merged))


if __name__ == "__main__":
    main()
