"""Write data/gold/claims_dev.jsonl and claims_eval.jsonl from the PRIMARY annotator's labels.

Gold labels come only from --primary; other annotators are for kappa only. Every label must
belong to the frozen claim pool's hash history. Prints counts and hashes, never text.
"""

import argparse
import hashlib
import sys

from legallens.config.settings import ROOT
from legallens.domain.errors import PoolIntegrityError
from legallens.evaluation.gold_claims import dump_lines, split_rows
from legallens.evaluation.gold_pool import load_pool, read_labels
from legallens.evaluation.verify import THRESHOLDS

GOLD = ROOT / "data" / "gold"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", required=True, metavar="ANNOTATOR")
    args = p.parse_args()
    try:
        pool = load_pool(GOLD / "claim_pool.jsonl", GOLD / "claim_pool.sha256")
        labels = GOLD / f"claims_labels_{args.primary}.jsonl"
        if not labels.exists():
            raise PoolIntegrityError(f"no label file for primary annotator {args.primary}")
        rows = split_rows(pool, read_labels(labels, pool, args.primary), args.primary)
        for split, items in rows.items():
            out = GOLD / f"claims_{split}.jsonl"
            text = dump_lines(items)
            if split == "dev" and THRESHOLDS.exists() and (
                not out.exists() or out.read_text() != text
            ):
                raise PoolIntegrityError("thresholds exist: the dev claims file is frozen")
            out.write_text(text)
            counts = {k: sum(r["label"] == k for r in items)
                      for k in ("supported", "unsupported", "skip")}
            sha = hashlib.sha256(text.encode()).hexdigest()
            print(f"{out.name}: n={len(items)} {counts} sha256={sha}")
    except PoolIntegrityError as exc:
        print(f"STOP: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
