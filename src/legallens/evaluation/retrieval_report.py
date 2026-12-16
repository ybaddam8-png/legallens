"""Retrieval results: per-arm CIs, paired differences, CSV and markdown. Numbers only."""

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from legallens.evaluation.retrieval_stats import mean_ci, paired_diff_ci

HEADLINE_ARM = "hybrid_rerank"
Metrics = Mapping[str, NDArray[np.float64]]
FIELDS = ["kind", "arm", "vs_arm", "metric", "n", "value", "ci_low", "ci_high",
          "corpus_sha256", "gold_sha256"]


class Row(NamedTuple):
    kind: str  # "arm" or "paired_diff"
    arm: str
    vs_arm: str
    metric: str
    n: int
    value: float
    ci_low: float
    ci_high: float


def build_rows(
    per_arm: Mapping[str, Metrics], idx: NDArray[np.int_], paired: Sequence[str]
) -> list[Row]:
    """One row per arm and metric; then headline-minus-other for the `paired` metrics."""
    rows = []
    for arm, metrics in per_arm.items():
        for name, values in metrics.items():
            rows.append(Row("arm", arm, "", name, len(values), *mean_ci(values, idx)))
    head = per_arm[HEADLINE_ARM]
    for other in (a for a in per_arm if a != HEADLINE_ARM):
        for name in paired:
            diff = paired_diff_ci(head[name], per_arm[other][name], idx)
            rows.append(Row("paired_diff", HEADLINE_ARM, other, name, len(head[name]), *diff))
    return rows


def write_csv(path: Path, rows: Sequence[Row], hashes: tuple[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for r in rows:
            nums = [f"{x:.4f}" for x in (r.value, r.ci_low, r.ci_high)]
            writer.writerow([*r[:5], *nums, *hashes])


def _table(rows: Sequence[Row], diff: bool) -> list[str]:
    head = "| arm | vs | metric | n | diff | 95% CI |"
    if not diff:
        head = "| arm | metric | n | mean | 95% CI |"
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        ci = f"[{r.ci_low:.3f}, {r.ci_high:.3f}]"
        if diff:
            out.append(f"| {r.arm} | {r.vs_arm} | {r.metric} | {r.n} | {r.value:+.3f} | {ci} |")
        else:
            out.append(f"| {r.arm} | {r.metric} | {r.n} | {r.value:.3f} | {ci} |")
    return out


def write_markdown(path: Path, rows: Sequence[Row], notes: Sequence[str]) -> None:
    arms = [r for r in rows if r.kind == "arm"]
    diffs = [r for r in rows if r.kind == "paired_diff"]
    lines = ["# Retrieval evaluation", "", *notes, "", "## Arms (headline arm first)", ""]
    lines += _table(arms, diff=False)
    lines += ["", "## Paired difference, headline arm minus each other arm", ""]
    lines += _table(diffs, diff=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
