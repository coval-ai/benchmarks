# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline: score transcripts against semantic annotations and write CSVs.

Standalone dev tool, not part of the runner.

Usage:
    uv run python scripts/score_semantic_wer.py \
        --transcripts transcripts.csv --out scores.csv \
        [--group-by persona,model --summary summary.csv] \
        [--annotations path/to/annotations.json]

The transcripts CSV needs ``sample_id`` and ``hypothesis`` columns; any other
columns are copied to the output. Annotations default to the packaged
``scripted-lines-v1.json``. Summary rows pool counts per group; they never
average per-row ratios.
"""

from __future__ import annotations

import argparse
import csv
from importlib.resources import files
from pathlib import Path

from coval_bench.metrics.semantic_wer import (
    SemanticAnnotationSet,
    SemanticWERResult,
    aggregate_semantic_wer,
    compute_semantic_wer,
)


def _load_annotations(path: Path | None) -> SemanticAnnotationSet:
    if path is None:
        text = files("coval_bench.datasets.semantic").joinpath("scripted-lines-v1.json").read_text()
    else:
        text = path.read_text()
    return SemanticAnnotationSet.model_validate_json(text)


def _row_scores(result: SemanticWERResult) -> dict[str, object]:
    return {
        "semantic_unit_error_rate": round(result.semantic_unit_error_rate * 100, 2),
        "core_errors": result.core_errors,
        "core_units": result.core_units,
        "qualifier_errors": result.qualifier_errors,
        "qualifier_units": result.qualifier_units,
        "semantic_success": result.semantic_utterance_success,
        "wer": round(result.wer.wer * 100, 2),
        "wrong_units": ";".join(
            f"{score.unit_id}={score.outcome}:{score.hypothesis_text or ''}"
            for score in result.unit_scores
            if score.outcome != "correct"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--group-by", default="")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    group_by = [column for column in args.group_by.split(",") if column]
    if bool(group_by) != bool(args.summary):
        parser.error("--group-by and --summary go together")

    annotations = _load_annotations(args.annotations)
    with args.transcripts.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    output_rows: list[dict[str, object]] = []
    groups: dict[tuple[str, ...], list[SemanticWERResult]] = {}
    for row in rows:
        sample = annotations.sample(row["sample_id"])
        result = compute_semantic_wer(sample.reference, row["hypothesis"], sample.semantic_units)
        output_rows.append({**row, **_row_scores(result)})
        groups.setdefault(tuple(row[column] for column in group_by), []).append(result)

    if output_rows:
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)

    if args.summary:
        with args.summary.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    *group_by,
                    "samples",
                    "semantic_unit_error_rate",
                    "core_unit_error_rate",
                    "semantic_success_rate",
                    "wer",
                ]
            )
            for key, results in sorted(groups.items()):
                pooled = aggregate_semantic_wer(results)
                writer.writerow(
                    [
                        *key,
                        pooled.samples,
                        round(pooled.semantic_unit_error_rate * 100, 2),
                        round(pooled.core_unit_error_rate * 100, 2),
                        round(pooled.semantic_utterance_success_rate * 100, 2),
                        round(pooled.wer * 100, 2),
                    ]
                )


if __name__ == "__main__":
    main()
