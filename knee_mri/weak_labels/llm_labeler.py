"""LLM-based weak labeler: reads each study's free-text report and predicts
1 (present) / 0 (absent) / -1 (uncertain/not mentioned) for each of the 12
conditions, using Claude's structured-outputs Messages API (client.messages.parse).

ASSUMPTION (flagged): LABEL_DEFINITIONS below are plain-language radiology
descriptions I wrote for this pipeline, not sourced from a clinical reference.
Review them against the competition's actual labeling guidelines before
trusting weak labels for training -- see docs/DATA.md.

This is an offline batch job, not part of the training loop. It never infers
from clinical priors/epidemiology by design -- the prompt explicitly forbids
it -- and runs directly on whatever language the report is written in rather
than pre-translating (detected language is logged for audit only).
"""
import argparse
import asyncio
import json
from pathlib import Path
from typing import Literal

import pandas as pd
from anthropic import AsyncAnthropic
from pydantic import create_model

from knee_mri.utils.config import DEFAULT_CONFIG_PATH, label_names, load_config_with_overrides
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)

LABEL_DEFINITIONS = {
    "ACL": "Anterior cruciate ligament tear or rupture (partial or complete).",
    "MCL": "Medial collateral ligament sprain or tear.",
    "Medial_Meniscus": "Medial meniscus tear of any grade or location.",
    "Lateral_Meniscus": "Lateral meniscus tear of any grade or location.",
    "Medial_OA": "Osteoarthritis / degenerative changes in the medial femorotibial compartment.",
    "Lateral_OA": "Osteoarthritis / degenerative changes in the lateral femorotibial compartment.",
    "PF_OA": "Osteoarthritis / degenerative changes in the patellofemoral compartment.",
    "Effusion": "Joint effusion (fluid within the knee joint capsule).",
    "Synovitis": "Synovitis or synovial inflammation/thickening.",
    "Bakers_Cyst": "Baker's (popliteal) cyst.",
    "Contusion": "Bone contusion / bone marrow edema from trauma (not a fracture).",
    "Fracture": "Any acute fracture of the bones imaged in the study.",
}

SYSTEM_PROMPT_TEMPLATE = """You are labeling knee MRI radiology reports for a research dataset. \
For each of the 12 conditions below, decide whether the report's Findings/Impression \
text states the condition is PRESENT (1), ABSENT or explicitly not seen (0), or the \
report does not clearly say either way (-1, uncertain).

Rules:
- Base your answer ONLY on what the report text actually states. Do NOT infer a \
finding from clinical priors, epidemiology, typical co-occurrence with other findings, \
or what "usually" accompanies a condition -- if the report doesn't mention it, use -1, \
not your own judgment about likelihood.
- The report may be written in any language. Read and label it directly; do not \
require translation. Report the ISO 639-1 code (or your best guess) of the language \
the report is written in as `detected_language`.
- A report with no findings at all mentioned for a condition is -1, not 0 -- 0 is only \
for an explicit negative statement (e.g. "no meniscal tear", "ACL intact").

Conditions:
{definitions}
"""


def _label_definitions_block():
    return "\n".join(f"- {name}: {desc}" for name, desc in LABEL_DEFINITIONS.items())


def build_label_schema(labels):
    fields = {lbl: (Literal[1, 0, -1], ...) for lbl in labels}
    fields["detected_language"] = (str, ...)
    return create_model("WeakLabelExtraction", **fields)


async def label_one_report(client, report_text, schema, model, semaphore):
    async with semaphore:
        try:
            response = await client.messages.parse(
                model=model,
                max_tokens=1024,
                system=SYSTEM_PROMPT_TEMPLATE.format(definitions=_label_definitions_block()),
                messages=[{"role": "user", "content": report_text}],
                output_format=schema,
            )
            return response.parsed_output
        except Exception as e:
            log.warning("Weak-labeling failed for a report: %s", e)
            return None


async def label_reports(reports_df, cfg, study_col, report_col):
    labels = label_names(cfg)
    schema = build_label_schema(labels)
    client = AsyncAnthropic()
    semaphore = asyncio.Semaphore(cfg.weak_labels.max_concurrent_requests)

    tasks = [
        label_one_report(client, row[report_col], schema, cfg.weak_labels.model, semaphore)
        for _, row in reports_df.iterrows()
    ]
    log.info("Labeling %d reports with %s (max %d concurrent requests)...",
             len(tasks), cfg.weak_labels.model, cfg.weak_labels.max_concurrent_requests)
    results = await asyncio.gather(*tasks)

    rows = []
    for (_, row), result in zip(reports_df.iterrows(), results):
        out = {study_col: row[study_col]}
        if result is None:
            out["detected_language"] = None
            for lbl in labels:
                out[lbl] = None
        else:
            out["detected_language"] = result.detected_language
            for lbl in labels:
                out[lbl] = getattr(result, lbl)
        rows.append(out)

    n_failed = sum(1 for r in results if r is None)
    if n_failed:
        log.warning("%d/%d reports failed to label and are null in the output", n_failed, len(results))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--reports-csv", required=True, help="CSV with study_col + report_col")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config_with_overrides(args.config)
    study_col = cfg.labels.study_col
    report_col = cfg.labels.report_col

    reports_df = pd.read_csv(args.reports_csv)
    reports_df = reports_df.dropna(subset=[report_col])

    result_df = asyncio.run(label_reports(reports_df, cfg, study_col, report_col))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    log.info("Wrote weak labels for %d studies to %s", len(result_df), output_path)


if __name__ == "__main__":
    main()
