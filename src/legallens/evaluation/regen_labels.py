"""Human labels for the ablation: round 0 claims plus the loop's new claims, by (clause, text)."""

from collections.abc import Iterable, Mapping, Sequence

from legallens.domain.errors import RegenLabelError
from legallens.stages.claims.labeling import Answer
from legallens.stages.claims.records import PoolRow, Verdict
from legallens.stages.regenerate.keys import claim_key

Key = tuple[str, str]


def label_index(
    sources: Iterable[tuple[Sequence[PoolRow], Mapping[str, Answer]]]
) -> dict[Key, Verdict]:
    """One label per (clause sha256, normalized claim text). Two files that disagree about the
    same claim stop the run; the same claim in several rows reuses one label."""
    index: dict[Key, Verdict] = {}
    conflicts = 0
    for rows, answers in sources:
        for row in rows:
            answer = answers.get(row.claim_id)
            if answer is None:
                continue
            key = claim_key(row.clause_sha256, row.claim_text)
            if index.setdefault(key, answer.label) != answer.label:
                conflicts += 1
    if conflicts:
        raise RegenLabelError(f"{conflicts} claim(s) carry conflicting labels across files")
    return index


def require_labels(index: Mapping[Key, Verdict], shown: Iterable[tuple[PoolRow, str]]) -> None:
    """Fail loudly, naming clause ids and a count only, if any displayed claim has no label."""
    missing = sorted({row.clause_id for row, text in shown
                      if claim_key(row.clause_sha256, text) not in index})
    if missing:
        raise RegenLabelError(
            f"displayed claims without a label in {len(missing)} clause(s): {', '.join(missing)}; "
            "label them with label_claims.py --pool regen_pool"
        )
