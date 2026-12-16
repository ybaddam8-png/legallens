import random
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from legallens.stages.claims.records import LabelRow, PoolRow, Verdict

REMINDER = (
    "Judge the claim against the CLAUSE only. supported = clause states or entails all of it; "
    "unsupported = any part contradicted or not stated; x = too vague, garbled or undecidable "
    "in about 30 s."
)
KEYS: dict[str, Verdict] = {"s": "supported", "u": "unsupported", "x": "skip"}
PROMPT = "[s]upported  [u]nsupported  [x] skip  [b]ack  [q]uit > "


class Answer(NamedTuple):
    label: Verdict
    labeled_at: str


class Io(NamedTuple):
    ask: Callable[[str], str]
    show: Callable[[str], None]


def shuffled_order(claim_ids: Sequence[str], seed: int) -> list[str]:
    """Seeded shuffle of the sorted ids; the position in this list is `order_index`."""
    order = sorted(claim_ids)
    random.Random(seed).shuffle(order)
    return order


class LabelSession:
    """Position over a fixed order. Answers overwrite, so going back and re-answering is safe."""

    def __init__(self, order: Sequence[str], answers: Mapping[str, Answer]) -> None:
        self.order = list(order)
        self.answers = dict(answers)
        self.pos = next((i for i, c in enumerate(self.order) if c not in self.answers), len(order))

    def current(self) -> str | None:
        return self.order[self.pos] if self.pos < len(self.order) else None

    def answer(self, answer: Answer) -> None:
        cid = self.current()
        if cid is not None:
            self.answers[cid] = answer
            self.pos += 1

    def back(self) -> None:
        self.pos = max(0, self.pos - 1)


def render(row: PoolRow, session: LabelSession) -> str:
    """Clause and ONE claim. Nothing about the summary, generator, flags or any model."""
    previous = session.answers.get(row.claim_id)
    seen = f"\n(your earlier answer: {previous.label})" if previous else ""
    return (
        f"\n--- {session.pos + 1}/{len(session.order)} ---\nCLAUSE:\n{row.clause_text}\n\n"
        f"CLAIM:\n{row.claim_text}{seen}"
    )


def run_labeling(
    session: LabelSession,
    rows: Mapping[str, PoolRow],
    io: Io,
    save: Callable[[Mapping[str, Answer]], None],
    clock: Callable[[], str],
) -> None:
    """Ask until the order is done or the user quits. `save` runs after every answer."""
    while True:
        cid = session.current()
        if cid is None:
            io.show("\nAll claims in this list are answered. [b] to revise, anything else quits.")
            if io.ask("> ").strip().lower() != "b":
                return
            session.back()
            continue
        io.show(render(rows[cid], session))
        key = io.ask(PROMPT).strip().lower()
        if key == "q":
            return
        if key == "b":
            session.back()
        elif key in KEYS:
            session.answer(Answer(KEYS[key], clock()))
            save(session.answers)
        else:
            io.show("Answer s, u, x, b or q.")


def label_rows(
    answers: Mapping[str, Answer],
    rows: Mapping[str, PoolRow],
    annotator: str,
    meta: tuple[str, int],
) -> list[LabelRow]:
    """Schema-shaped records in shuffled order. meta = (pool_sha256, order seed)."""
    pool_sha, seed = meta
    order = {cid: i for i, cid in enumerate(shuffled_order(list(rows), seed))}
    return [
        LabelRow(
            id=cid,
            contract_id=rows[cid].contract_id,
            clause_text=rows[cid].clause_text,
            clause_span_raw=rows[cid].clause_span_raw,
            claim_text=rows[cid].claim_text,
            label=a.label,
            annotator=annotator,
            labeled_at=a.labeled_at,
            pool_claim_id=cid,
            pool_sha256=pool_sha,
            order_seed=seed,
            order_index=order[cid],
        )
        for cid, a in sorted(answers.items(), key=lambda kv: order[kv[0]])
    ]
