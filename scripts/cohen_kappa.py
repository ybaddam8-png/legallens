"""Cohen's kappa between two annotators on the claims both answered (skips dropped, counted)."""

import argparse
import sys

from legallens.config.settings import ROOT
from legallens.domain.errors import PoolIntegrityError
from legallens.evaluation.gold_claims import agreement
from legallens.evaluation.gold_pool import load_pool, read_labels

GOLD = ROOT / "data" / "gold"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotator_a")
    p.add_argument("annotator_b")
    args = p.parse_args()
    try:
        pool = load_pool(GOLD / "claim_pool.jsonl", GOLD / "claim_pool.sha256")
        a, b = (
            read_labels(GOLD / f"claims_labels_{n}.jsonl", pool, n)
            for n in (args.annotator_a, args.annotator_b)
        )
        r = agreement(a, b)
    except (PoolIntegrityError, ValueError) as exc:
        print(f"STOP: {exc}")
        return 1
    print(f"answered by both={r.n_both} dropped for skip={r.n_skip} used={r.n_used} "
          f"kappa={r.kappa:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
