"""LLM-based weak labeler: reads each study's free-text report and predicts
1 (present) / 0 (absent) / -1 (uncertain/not mentioned) for each of the 12
conditions, using structured-output extraction. Supports two backends,
selected via cfg.weak_labels.provider:
  - "anthropic": Claude's Messages API (client.messages.parse).
  - "vertex_ai": Gemini via Vertex AI (google-genai SDK, vertexai=True).
    Requires GOOGLE_APPLICATION_CREDENTIALS (service account key path),
    GCP_PROJECT_ID, and GCP_LOCATION in the environment (see .env.example
    at the repo root for the variable names -- put real values in .env,
    which is gitignored).

ASSUMPTION (flagged): LABEL_DEFINITIONS below are plain-language radiology
descriptions I wrote for this pipeline, not sourced from a clinical reference.
Review them against the competition's actual labeling guidelines before
trusting weak labels for training -- see docs/DATA.md.

This is an offline batch job, not part of the training loop. It never infers
from clinical priors/epidemiology by design -- the prompt explicitly forbids
it -- and runs directly on whatever language the report is written in rather
than pre-translating (detected language is logged for audit only).

Provider switch history: originally Anthropic-only. Switched default to
Vertex AI/Gemini after a real Anthropic credit-balance exhaustion mid-run
(3,136/4,407 calls failed) -- extended-thinking token usage on harder reports
inflated actual cost well past the pre-run estimate. Both backends now
explicitly disable extended thinking for this task (see
label_one_report_gemini's thinking_budget=0) since a bounded 12-way
classification doesn't need it, and leaving it on is exactly what caused
the cost blowup.

Second incident, same root cause pattern (untested assumption about a
provider's real-world limits): the first full Vertex AI run (max_concurrent_
requests=8, all ~4,407 calls fired via asyncio.gather with no ramp-up) hit
429 RESOURCE_EXHAUSTED on 4,330/4,407 calls -- the animatelearn GCP project's
default per-project Gemini quota is far below 8 concurrent/req-per-minute.
Fixed with two changes: (1) _gemini_retry/_anthropic_retry (tenacity decorators
on _call_gemini/_call_anthropic below) now retry specifically on rate-limit
errors (and only those -- a real schema/parsing error retrying wouldn't fix)
with exponential backoff, so a transient 429 no longer permanently drops that
study's label; (2) max_concurrent_requests dropped to 2 in configs/base.yaml
for the vertex_ai provider. If 429s are still frequent after this, the fix
is a quota increase request in the GCP Console (IAM & Admin -> Quotas,
filter to "Generative Language API" / Vertex AI), not more retry tuning.
"""
import argparse
import asyncio
import collections
import json
import logging
import os
import time
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import create_model
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from knee_mri.utils.config import DEFAULT_CONFIG_PATH, label_names, load_config_with_overrides
from knee_mri.utils.logging import get_logger

log = get_logger(__name__)


def _is_gemini_rate_limit(exc):
    from google.genai import errors as genai_errors

    return isinstance(exc, genai_errors.APIError) and exc.code == 429


def _is_anthropic_rate_limit(exc):
    import anthropic

    return isinstance(exc, anthropic.RateLimitError)


# Up to 8 attempts, waiting 1-120s (exponential + jitter) between each --
# retries ONLY rate-limit errors. Any other exception (bad schema, malformed
# report, auth failure, etc.) is not retryable and should fail immediately,
# same as before -- retrying a non-transient error just burns quota for no
# benefit and hides the real problem.
#
# A 60-report burst test (max_concurrent_requests=2, no pacing) still hit
# 429 on ~1/5 of calls even with retries -- the animatelearn project's Gemini
# quota is evidently a requests-per-minute cap, not a concurrency cap, so
# reactive backoff alone isn't enough; _RateLimiter below paces requests
# proactively to stay under it, and this retry is the backstop for whatever
# still slips through.
_gemini_retry = retry(
    retry=retry_if_exception(_is_gemini_rate_limit),
    wait=wait_random_exponential(multiplier=1, max=120),
    stop=stop_after_attempt(8),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)

_anthropic_retry = retry(
    retry=retry_if_exception(_is_anthropic_rate_limit),
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(6),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)


class _RateLimiter:
    """Sliding-window pacer: acquire() blocks until issuing another call
    would keep the count of calls in the last `period` seconds at or under
    `max_calls`. Proactive complement to the reactive retry-with-backoff
    above -- staying under the quota is cheaper than hitting it and backing
    off repeatedly."""

    def __init__(self, max_calls, period=60.0):
        self.max_calls = max_calls
        self.period = period
        self._timestamps = collections.deque()
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] > self.period:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_calls:
                    self._timestamps.append(now)
                    return
                await asyncio.sleep(self._timestamps[0] + self.period - now + 0.05)

LABEL_DEFINITIONS = {
    # Keys must match label_names(cfg) exactly (real train.csv header: spaces,
    # not underscores, and "Baker's" with an apostrophe) -- these feed both
    # the prompt's condition list AND the pydantic schema field names via
    # build_label_schema, so a mismatch here would have the model reading
    # definitions for names that don't match what it's actually asked to fill in.
    "ACL": "Anterior cruciate ligament tear or rupture (partial or complete).",
    "MCL": "Medial collateral ligament sprain or tear.",
    "Medial Meniscus": "Medial meniscus tear of any grade or location.",
    "Lateral Meniscus": "Lateral meniscus tear of any grade or location.",
    "Medial OA": "Osteoarthritis / degenerative changes in the medial femorotibial compartment.",
    "Lateral OA": "Osteoarthritis / degenerative changes in the lateral femorotibial compartment.",
    "PF OA": "Osteoarthritis / degenerative changes in the patellofemoral compartment.",
    "Effusion": "Joint effusion (fluid within the knee joint capsule).",
    "Synovitis": "Synovitis or synovial inflammation/thickening.",
    "Baker's": "Baker's (popliteal) cyst.",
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


def _check_label_definitions(labels):
    missing_defs = set(labels) - set(LABEL_DEFINITIONS)
    if missing_defs:
        raise ValueError(
            f"LABEL_DEFINITIONS is missing definitions for {missing_defs} -- it must have "
            f"exactly the same keys as label_names(cfg), or the prompt's condition "
            f"descriptions silently stop matching the schema fields the model fills in."
        )


def build_label_schema(labels):
    """Anthropic-compatible schema: int literals, matches messages.parse's
    JSON-schema handling directly."""
    _check_label_definitions(labels)
    fields = {lbl: (Literal[1, 0, -1], ...) for lbl in labels}
    fields["detected_language"] = (str, ...)
    return create_model("WeakLabelExtraction", **fields)


def build_label_schema_gemini(labels):
    """Vertex AI/Gemini requires string enum values -- its Schema conversion
    (google.genai._transformers.t_schema) rejects int literals with a
    pydantic ValidationError (confirmed empirically). Values get converted
    back to int in label_one_report_gemini after parsing."""
    _check_label_definitions(labels)
    fields = {lbl: (Literal["1", "0", "-1"], ...) for lbl in labels}
    fields["detected_language"] = (str, ...)
    return create_model("WeakLabelExtractionGemini", **fields)


@_anthropic_retry
async def _call_anthropic(client, report_text, schema, model, system_prompt):
    response = await client.messages.parse(
        model=model,
        # Generous ceiling, not a cost driver (billed by actual usage,
        # not max_tokens) -- observed truncated/invalid JSON at 1024
        # on at least one harder report, most likely because the
        # model's internal reasoning ate into the budget before it
        # could finish emitting the small structured output.
        max_tokens=4096,
        system=system_prompt,
        messages=[{"role": "user", "content": report_text}],
        output_format=schema,
        # Explicit, not default: on claude-sonnet-5 / claude-opus-5 omitting
        # `thinking` runs ADAPTIVE thinking -- the cost blowup described in
        # the module docstring. A bounded 12-way classification doesn't need
        # it. (Fable 5/5.1 and Opus 5.5 reject "disabled" with a 400; use
        # low effort there instead if you switch to one of those models.)
        thinking={"type": "disabled"},
    )
    return response.parsed_output


async def label_one_report_anthropic(client, report_text, schema, model, semaphore, system_prompt):
    async with semaphore:
        try:
            return await _call_anthropic(client, report_text, schema, model, system_prompt)
        except Exception as e:
            log.warning("Weak-labeling failed for a report: %s", e)
            return None


@_gemini_retry
async def _call_gemini(client, report_text, schema, model, system_prompt, rate_limiter):
    from google.genai import types

    # Acquired on every attempt, including retries -- a retry that fires
    # immediately after a 429 without re-pacing would just trip the same
    # quota again.
    await rate_limiter.acquire()
    response = await client.aio.models.generate_content(
        model=model,
        contents=report_text,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=schema,
            # This is a bounded 12-way classification task, not a
            # task needing multi-step reasoning -- extended thinking
            # here only adds latency and cost with no accuracy
            # benefit, and unbounded thinking-token usage is exactly
            # what blew past the cost estimate on the Anthropic side
            # (see module docstring).
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    parsed = response.parsed
    # Convert the schema's string '1'/'0'/'-1' back to int so the
    # output rows are identical in shape regardless of provider.
    labels = [f for f in parsed.model_fields if f != "detected_language"]
    values = {lbl: int(getattr(parsed, lbl)) for lbl in labels}
    values["detected_language"] = parsed.detected_language
    return values


async def label_one_report_gemini(client, report_text, schema, model, semaphore, system_prompt, rate_limiter):
    async with semaphore:
        try:
            return await _call_gemini(client, report_text, schema, model, system_prompt, rate_limiter)
        except Exception as e:
            log.warning("Weak-labeling failed for a report: %s", e)
            return None


def _result_to_dict(result, labels):
    """Normalizes either provider's result to {label: int, detected_language: str}."""
    if isinstance(result, dict):  # vertex_ai path already returns a dict
        return result
    out = {lbl: getattr(result, lbl) for lbl in labels}
    out["detected_language"] = result.detected_language
    return out


def _load_cache(cache_path):
    """study_id -> result dict for every report already labeled successfully."""
    done = {}
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    done[rec["study_id"]] = rec["result"]
    return done


async def label_reports(reports_df, cfg, study_col, report_col, cache_path=None):
    """cache_path: optional JSONL file. Each successful label is appended to it
    as it arrives, and already-cached studies are skipped -- so a job killed
    partway through (preemption, time limit) resumes where it stopped instead
    of re-paying for every call. Failed calls aren't cached, so a rerun retries them."""
    labels = label_names(cfg)
    done = _load_cache(cache_path)
    todo_df = reports_df[~reports_df[study_col].astype(str).isin(done)]
    if done:
        log.info("Resuming from %s: %d reports already labeled, %d to go", cache_path, len(reports_df) - len(todo_df), len(todo_df))

    provider = getattr(cfg.weak_labels, "provider", "anthropic")
    system_prompt_text = SYSTEM_PROMPT_TEMPLATE.format(definitions=_label_definitions_block())

    if provider == "anthropic":
        from anthropic import AsyncAnthropic

        schema = build_label_schema(labels)
        client = AsyncAnthropic()
        # The system prompt is identical across every call in this batch job --
        # cache it (ephemeral, ~5min TTL, refreshed by each read) so only the
        # first call in a burst pays full input price for it; every other call
        # reads the cached prefix at a fraction of the cost. Report text (unique
        # per call) stays in `messages`, uncached, as it must.
        system_prompt = [{"type": "text", "text": system_prompt_text, "cache_control": {"type": "ephemeral"}}]
        semaphore = asyncio.Semaphore(cfg.weak_labels.max_concurrent_requests)
        def make_call(report_text):
            return label_one_report_anthropic(client, report_text, schema, cfg.weak_labels.model, semaphore, system_prompt)
    elif provider == "vertex_ai":
        from google import genai

        missing_env = [v for v in ("GCP_PROJECT_ID", "GCP_LOCATION", "GOOGLE_APPLICATION_CREDENTIALS") if not os.environ.get(v)]
        if missing_env:
            raise RuntimeError(
                f"weak_labels.provider=vertex_ai needs {missing_env} set -- put them in .env at the repo root "
                "(see .env.example) or export them."
            )
        schema = build_label_schema_gemini(labels)
        client = genai.Client(
            vertexai=True,
            project=os.environ["GCP_PROJECT_ID"],
            location=os.environ["GCP_LOCATION"],
        )
        semaphore = asyncio.Semaphore(cfg.weak_labels.max_concurrent_requests)
        # Proactive pacing (see _RateLimiter docstring) -- concurrency alone
        # doesn't prevent tripping a requests-per-minute quota.
        rate_limiter = _RateLimiter(getattr(cfg.weak_labels, "max_requests_per_minute", 20))
        def make_call(report_text):
            return label_one_report_gemini(
                client, report_text, schema, cfg.weak_labels.model, semaphore, system_prompt_text, rate_limiter
            )
    else:
        raise ValueError(f"Unknown weak_labels.provider: {provider!r} (expected 'anthropic' or 'vertex_ai')")

    cache_file = open(cache_path, "a") if cache_path is not None else None

    async def label_and_cache(study_id, report_text):
        result = await make_call(report_text)
        if result is None:
            return None
        values = _result_to_dict(result, labels)
        if cache_file is not None:
            # Single-threaded event loop: this write+flush can't interleave with another task's.
            cache_file.write(json.dumps({"study_id": str(study_id), "result": values}) + "\n")
            cache_file.flush()
        return values

    log.info("Labeling %d reports with %s/%s (max %d concurrent requests)...",
             len(todo_df), provider, cfg.weak_labels.model, cfg.weak_labels.max_concurrent_requests)
    try:
        new_results = await asyncio.gather(
            *(label_and_cache(row[study_col], row[report_col]) for _, row in todo_df.iterrows())
        )
    finally:
        if cache_file is not None:
            cache_file.close()
    for (_, row), result in zip(todo_df.iterrows(), new_results):
        if result is not None:
            done[str(row[study_col])] = result

    rows = []
    for _, row in reports_df.iterrows():
        result = done.get(str(row[study_col]))
        out = {study_col: row[study_col], "detected_language": result["detected_language"] if result else None}
        for lbl in labels:
            out[lbl] = result[lbl] if result else None
        rows.append(out)

    n_failed = sum(1 for r in rows if r["detected_language"] is None and all(r[lbl] is None for lbl in labels))
    if n_failed:
        log.warning("%d/%d reports failed to label and are null in the output -- rerun to retry them", n_failed, len(rows))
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

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output_path.with_name(output_path.name + ".partial.jsonl")
    result_df = asyncio.run(label_reports(reports_df, cfg, study_col, report_col, cache_path=cache_path))

    result_df.to_csv(output_path, index=False)
    log.info("Wrote weak labels for %d studies to %s", len(result_df), output_path)


if __name__ == "__main__":
    main()
