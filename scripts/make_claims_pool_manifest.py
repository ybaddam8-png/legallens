"""Verifier split and claim-pool manifest from CUAD VAL contracts only. Offline; no LLM call.

Writes data/splits/verifier_split.json and data/gold/claims_pool_manifest.json. Both are frozen:
an existing file is recomputed and compared, never overwritten. Prints counts and sha256 only.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import make_cuad_split as cuad
import prep_cuad

from legallens.stages.claims.sampling import Rule, eligible, rank_clauses, split_contracts

SPLIT = cuad.ROOT / "data" / "splits" / "verifier_split.json"
MANIFEST = cuad.ROOT / "data" / "gold" / "claims_pool_manifest.json"
REGISTERED = "2026-12-16"
RUN_DEV, RUN_EVAL = 60, 32
NOTES = [
    f"Pre-registered {REGISTERED}, before any label exists.",
    "Reserve clauses (dev ranks 61-80, eval ranks 33-45) are unlocked strictly in rank order, "
    "never chosen by content.",
    "(a) If after labeling all dev claims from dev ranks 1-60 there are fewer than 40 "
    "unsupported: unlock dev ranks 61-80 and label them.",
    "(b) If still fewer than 40: build the targeted-mutation set (number, duration, party, "
    "negation edits of supported claims) in its own file with source=mutation, reported "
    "separately, never mixed into the generated-claims numbers.",
    "(c) If total non-skip labeled claims (dev + eval) are fewer than 200: unlock eval ranks "
    "33-45.",
]


def render(obj: dict[str, Any]) -> str:
    return json.dumps(obj, indent=1, sort_keys=True) + "\n"


def entries(picked: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "rank": i, "contract_id": c.contract_id, "clause_id": c.clause_id,
            "span": list(c.span), "clause_sha256": c.clause_sha256, "words": c.words,
            "category": c.category,
        }
        for i, c in enumerate(picked, 1)
    ]


def build() -> tuple[dict[str, Any], dict[str, Any]]:
    rule = Rule()
    rows = prep_cuad.rehydrate("val")
    categories = json.loads((prep_cuad.OUT / "categories.json").read_text())
    ids = sorted({r["contract_id"] for r in rows})
    seeds = set(json.loads(cuad.OUT.read_text())["seed_contracts"])
    if seeds & set(ids):
        raise SystemExit("STOP: a seed contract is in val")
    dev, evl = split_contracts(ids, rule.seed)
    split = {
        "registered": REGISTERED, "seed": rule.seed, "source": "data/processed/val.jsonl",
        "val_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "counts": {"dev": len(dev), "eval": len(evl)}, "dev": dev, "eval": evl,
    }
    cands = eligible(rows, categories, rule)
    manifest = {
        "registered": REGISTERED, "notes": NOTES, "rule": rule._asdict(),
        "default_run": {"dev": RUN_DEV, "eval": RUN_EVAL},
        "verifier_split_sha256": hashlib.sha256(render(split).encode()).hexdigest(),
        "eligible_clauses": len(cands),
        "dev": entries(rank_clauses(cands, dev, rule.dev_ranked, rule, "dev")),
        "eval": entries(rank_clauses(cands, evl, rule.eval_ranked, rule, "eval")),
    }
    return split, manifest


def settle(path: Path, text: str) -> str:
    """Write a new file; for an existing one require identical bytes."""
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"STOP: {path.name} exists and differs from the recomputed one")
        return "unchanged"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return "written"


def main() -> int:
    split, manifest = build()
    for path, obj in ((SPLIT, split), (MANIFEST, manifest)):
        text = render(obj)
        state = settle(path, text)
        print(f"{path.name}: {state} sha256={hashlib.sha256(text.encode()).hexdigest()}")
    print(f"contracts dev={split['counts']['dev']} eval={split['counts']['eval']}")
    print(f"eligible clauses={manifest['eligible_clauses']} ranked dev={len(manifest['dev'])} "
          f"eval={len(manifest['eval'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
