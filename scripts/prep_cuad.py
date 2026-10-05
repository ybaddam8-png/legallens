"""CUAD -> per-clause multi-label data: data/processed/{train,val}.jsonl. Never builds test.

Prints counts only; no clause text, no contract ids.
"""

import collections
import json
import sys
from typing import Any

import make_cuad_split as cuad

from legallens.stages.classify.prep_cuad import label_clauses
from legallens.stages.ingest.normalize import normalize_text
from legallens.stages.segment.segment import segment

OUT = cuad.ROOT / "data" / "processed"
UNMATCHED_FLAG = 0.10


def rehydrate(split: str) -> list[dict[str, Any]]:
    """Rows of data/processed/<split>.jsonl plus `text`, rebuilt from the canonical text."""
    rows = [json.loads(line) for line in (OUT / f"{split}.jsonl").read_text().splitlines()]
    contracts = cuad.read_contracts({r["contract_id"] for r in rows})
    canonical = {t: normalize_text(ctx).text for t, (ctx, _) in contracts.items()}
    for r in rows:
        r["text"] = canonical[r["contract_id"]][r["span"][0] : r["span"][1]]
    return rows


def main() -> int:
    manifest = json.loads(cuad.OUT.read_text())
    wanted = {"train": manifest["train"], "val": manifest["val"]}
    contracts = cuad.read_contracts(set(wanted["train"]) | set(wanted["val"]))
    categories = sorted({c for _, answers in contracts.values() for c in answers})
    if len(categories) != 41:
        print(f"STOP: expected 41 categories, found {len(categories)}")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "categories.json").write_text(json.dumps(categories, indent=1) + "\n")
    seen: collections.Counter[str] = collections.Counter()
    missed: collections.Counter[str] = collections.Counter()
    for split, ids in wanted.items():
        positives = [0] * len(categories)
        n = 0
        with (OUT / f"{split}.jsonl").open("w") as f:
            for contract_id in ids:
                context, answers = contracts[contract_id]
                norm = normalize_text(context)
                clauses = segment(norm.text)
                labels, outcomes = label_clauses(norm, clauses, answers, categories)
                for category, matched in outcomes:
                    seen[category] += 1
                    missed[category] += not matched
                for clause, vector in zip(clauses, labels, strict=True):
                    row = {
                        "contract_id": contract_id,
                        "clause_id": clause.id,
                        "span": [clause.span.start, clause.span.end],
                        "labels": vector,
                    }
                    f.write(json.dumps(row) + "\n")
                    positives = [p + v for p, v in zip(positives, vector, strict=True)]
                    n += 1
        print(f"{split}: {n} clauses, {len(ids)} contracts")
        print(f"{split} positive clauses per class:", dict(zip(categories, positives, strict=True)))
    total, lost = sum(seen.values()), sum(missed.values())
    flag = "FLAG >10% " if lost / total > UNMATCHED_FLAG else ""
    print(f"{flag}answers: {total - lost} labeled >=1 clause, {lost} none ({lost / total:.1%})")
    worst = sorted(seen, key=lambda c: -missed[c] / seen[c])[:5]
    print("highest unmatched %:", {c: f"{missed[c] / seen[c]:.1%} of {seen[c]}" for c in worst})
    return 0


if __name__ == "__main__":
    sys.exit(main())
