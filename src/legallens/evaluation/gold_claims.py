"""Per-split gold claim files from one primary annotator, and two-annotator agreement.

Gold comes only from the primary annotator; other annotators are used for kappa only.
"""

import json
from collections.abc import Mapping
from typing import Any, NamedTuple

from legallens.evaluation.gold_pool import LoadedPool
from legallens.stages.claims.labeling import Answer
from legallens.stages.claims.records import Split
from legallens.stages.verify.metrics import cohen_kappa


class Agreement(NamedTuple):
    n_both: int
    n_skip: int
    n_used: int
    kappa: float


def split_rows(
    pool: LoadedPool, answers: Mapping[str, Answer], primary: str
) -> dict[Split, list[dict[str, Any]]]:
    """Gold rows (skips kept, counted later) of the claims the primary annotator answered."""
    out: dict[Split, list[dict[str, Any]]] = {"dev": [], "eval": []}
    for row in sorted(pool.rows, key=lambda r: r.claim_id):
        answer = answers.get(row.claim_id)
        if answer is None:
            continue
        out[row.split].append(
            {
                "id": row.claim_id,
                "contract_id": row.contract_id,
                "clause_text": row.clause_text,
                "claim_text": row.claim_text,
                "label": answer.label,
                "annotator": primary,
                "split": row.split,
                "pool_claim_id": row.claim_id,
                "pool_sha256": pool.sha256,
            }
        )
    return out


def dump_lines(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def agreement(a: Mapping[str, Answer], b: Mapping[str, Answer]) -> Agreement:
    """Kappa over supported/unsupported on claims both annotators answered; skips are dropped."""
    both = sorted(a.keys() & b.keys())
    kept = [c for c in both if "skip" not in (a[c].label, b[c].label)]
    kappa = cohen_kappa([a[c].label for c in kept], [b[c].label for c in kept])
    return Agreement(len(both), len(both) - len(kept), len(kept), kappa)
