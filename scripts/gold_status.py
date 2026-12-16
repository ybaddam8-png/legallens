"""Counts of labeled claims per split. No claim text and no verifier numbers."""

import sys

from legallens.config.settings import ROOT
from legallens.domain.errors import PoolIntegrityError
from legallens.evaluation.gold_pool import load_pool, read_labels
from legallens.stages.claims import status as st

GOLD = ROOT / "data" / "gold"


def main() -> int:
    try:
        pool = load_pool(GOLD / "claim_pool.jsonl", GOLD / "claim_pool.sha256")
        per: dict[str, dict[str, str]] = {}
        for path in sorted(GOLD.glob("claims_labels_*.jsonl")):
            name = path.stem.removeprefix("claims_labels_")
            per[name] = {c: a.label for c, a in read_labels(path, pool, name).items()}
    except PoolIntegrityError as exc:
        print(f"STOP: {exc}")
        return 1
    print(f"pool rows={len(pool.rows)} sha256={pool.sha256[:16]} annotators={sorted(per)}")
    for name, labels in per.items():
        show(f"annotator {name}", st.split_counts(pool.rows, labels))
    merged, disputed = st.merge_labels(per)
    counts = st.split_counts(pool.rows, merged)
    show("merged (first annotator by name wins)", counts)
    print(f"claims labeled differently by two annotators: {disputed}")
    print(f"dev unsupported still needed for {st.DEV_UNSUPPORTED_TARGET}: "
          f"{st.unsupported_still_needed(counts['dev'])}")
    kept = sum(c.supported + c.unsupported for c in counts.values())
    print(f"non-skip labeled {kept} of {st.GOLD_TARGET} target")
    return 0


def show(title: str, counts: dict[str, st.Counts]) -> None:
    print(title)
    for split, c in counts.items():
        print(f"  {split}: supported={c.supported} unsupported={c.unsupported} skip={c.skip} "
              f"unlabeled={c.unlabeled} skip rate={st.skip_rate(c):.1%}")


if __name__ == "__main__":
    sys.exit(main())
