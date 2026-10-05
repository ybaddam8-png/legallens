import json

import pytest

from legallens.domain.models import NormalizedText, Span
from legallens.stages.classify.prep_cuad import category_of, downsample_zero, label_clauses
from legallens.stages.ingest.normalize import normalize_text
from legallens.stages.segment.segment import segment
from tests.fixtures.cuad import ROOT, load_manifest

CATEGORIES = [f"cat{i:02d}" for i in range(41)]
CLAUSE = "The   Supplier\tshall deliver goods{i} to the Buyer within thirty days of each order{i}."
RAW = "\n\n  ".join(f"{i + 1}.  Heading{i}.\t{CLAUSE.format(i=i)}" for i in range(4))
PROCESSED = ROOT / "data" / "processed"


def _setup() -> tuple[NormalizedText, tuple, list[Span]]:  # type: ignore[type-arg]
    norm = normalize_text(RAW)
    clauses = segment(norm.text)
    assert len(clauses) == 4
    return norm, clauses, [norm.to_raw(c.span) for c in clauses]


def _label(answer: tuple[int, int]) -> tuple[list[list[int]], list[tuple[str, bool]]]:
    norm, clauses, _ = _setup()
    return label_clauses(norm, clauses, {"cat03": [answer]}, CATEGORIES)


def _hits(labels: list[list[int]]) -> list[int]:
    return [i for i, row in enumerate(labels) if row[3]]


def test_canonical_to_raw_offsets_survive_whitespace_heavy_text() -> None:
    norm, clauses, raw = _setup()
    for clause, span in zip(clauses, raw, strict=True):
        assert RAW[span.start] == clause.text[0] and RAW[span.end - 1] == clause.text[-1]


def test_span_fully_inside_one_clause() -> None:
    start = RAW.index("goods1")
    labels, outcomes = _label((start, len("goods1 to the Buyer")))
    assert _hits(labels) == [1] and outcomes == [("cat03", True)]
    assert all(len(row) == 41 for row in labels)


def test_partial_overlap_under_half_labels_nothing_else() -> None:
    _, _, raw = _setup()
    start = raw[0].end - 30  # 30 chars in clause 0, 70 in clause 1
    assert _hits(_label((start, (raw[1].start + 70) - start))[0]) == [1]
    assert _hits(_label((raw[0].end - 70, 70 + 30 + (raw[1].start - raw[0].end)))[0]) == [0]


def test_span_inside_the_overlap_of_two_windows_labels_both() -> None:
    raw = " ".join(f"w{i}" for i in range(800)) + "."
    norm = normalize_text(raw)
    clauses = segment(norm.text)
    start = raw.index("w310 ")
    answer = {"cat03": [(start, raw.index(" w340") - start)]}
    labels, _ = label_clauses(norm, clauses, answer, CATEGORIES)
    assert _hits(labels) == [0, 1]


def test_span_across_many_clauses_can_match_none() -> None:
    _, _, raw = _setup()
    start, end = raw[0].end - 10, raw[3].start + 10
    labels, outcomes = _label((start, end - start))
    assert _hits(labels) == [] and outcomes == [("cat03", False)]


def test_no_answer_gives_all_zero_vectors() -> None:
    norm, clauses, _ = _setup()
    labels, outcomes = label_clauses(norm, clauses, {"cat03": []}, CATEGORIES)
    assert not any(any(row) for row in labels) and outcomes == []


def test_category_is_parsed_from_the_question() -> None:
    q = (
        'Highlight the parts (if any) of this contract related to "Cap On Liability" that '
        "should be reviewed by a lawyer. Details: Does the contract include a cap?"
    )
    assert category_of(q) == "Cap On Liability"
    with pytest.raises(ValueError):
        category_of("What is the weather?")


def _rows(positives: int, zeros: int) -> list[dict[str, list[int]]]:
    return [{"labels": [1, 0]}] * positives + [{"labels": [0, 0]}] * zeros


def test_downsample_keeps_positives_and_caps_zeros_at_three_to_one() -> None:
    rows = [{"id": i, "labels": [int(i < 10)]} for i in range(110)]
    out = downsample_zero(rows, seed=42)
    assert sum(any(r["labels"]) for r in out) == 10 and len(out) == 40
    assert out == downsample_zero(rows, seed=42) and out != downsample_zero(rows, seed=7)
    assert [r["id"] for r in out] == sorted(r["id"] for r in out)


def test_downsample_keeps_all_zeros_when_there_are_few() -> None:
    assert len(downsample_zero(_rows(10, 12), seed=42)) == 22


@pytest.mark.skipif(not (PROCESSED / "val.jsonl").exists(), reason="run scripts/prep_cuad.py")
def test_processed_files_respect_the_split() -> None:
    manifest = load_manifest()
    assert not (PROCESSED / "test.jsonl").exists()
    seen: dict[str, set[str]] = {}
    for split in ("train", "val"):
        lines = (PROCESSED / f"{split}.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        assert all(len(r["labels"]) == 41 for r in rows)
        ids = {r["contract_id"] for r in rows}
        assert ids == set(manifest[split])
        seen[split] = ids
    assert not seen["train"] & seen["val"]
