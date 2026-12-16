import ast
import json
from pathlib import Path

import numpy as np
import pytest

from legallens.config.settings import Settings
from legallens.domain.errors import GoldRetrievalError
from legallens.domain.regs import ScoredChunk
from legallens.evaluation import retrieval_eval as ev
from legallens.evaluation import retrieval_report as rep
from legallens.evaluation.gold_retrieval import (
    GoldQuery,
    check_gold,
    corpus_sections,
    read_gold,
)
from legallens.evaluation.retrieval_stats import mean_ci, paired_diff_ci, resample_indices
from tests.fixtures.cuad import ROOT
from tests.fixtures.regs import ACT
from tests.fixtures.retrieval import make_chunk

HASH = "c" * 64
CHUNKS = [make_chunk(f"s{n}-{o}", section=str(n), ordinal=o) for n in range(1, 13) for o in (0, 1)]
BY_ID = {c.chunk_id: c for c in CHUNKS}


def row(rid: str = "q1", query: str = "some words", sections: tuple[str, ...] = ("1",),
        sha: str = HASH, **extra: object) -> dict:  # type: ignore[type-arg]
    return {"id": rid, "query": query, "annotator": "a", "corpus_sha256": sha,
            "relevant_sections": [{"act": ACT, "section": s} for s in sections], **extra}


def test_valid_rows_pass() -> None:
    assert check_gold([row("a"), row("b", "other words")], CHUNKS, HASH) == []


@pytest.mark.parametrize(
    ("rows", "needle"),
    [
        ([row(sha="d" * 64)], "corpus_sha256 differs"),
        ([row(sections=("999",))], "not in the corpus"),
        ([row("a"), row("a", "x y")], "duplicate id"),
        ([row("a", "Same  Words"), row("b", "same words")], "same query as a"),
        ([{"id": "z", "query": "q"}], "fails the schema"),
        ([row(sections=())], "fails the schema"),
    ],
)
def test_gold_problems_are_named_without_query_text(rows: list, needle: str) -> None:  # type: ignore[type-arg]
    problems = check_gold(rows, CHUNKS, HASH)
    assert any(needle in p for p in problems)
    assert not any("some words" in p or "Same" in p for p in problems)


def test_read_gold_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(GoldRetrievalError, match="missing"):
        read_gold(tmp_path / "none.jsonl", CHUNKS, HASH)
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(row(sha="d" * 64)) + "\n")
    with pytest.raises(GoldRetrievalError, match="corpus_sha256 differs"):
        read_gold(path, CHUNKS, HASH)
    path.write_text("not json\n")
    with pytest.raises(GoldRetrievalError, match="line 1"):
        read_gold(path, CHUNKS, HASH)
    path.write_text(json.dumps(row(smoke_only=True)) + "\n")
    with pytest.raises(GoldRetrievalError, match="only smoke_only"):
        read_gold(path, CHUNKS, HASH)


def test_read_gold_skips_smoke_rows_and_counts_them(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in
                              [row("a"), row("b", "x y", smoke_only=True)]) + "\n")
    queries, skipped = read_gold(path, CHUNKS, HASH)
    assert [q.id for q in queries] == ["a"] and skipped == 1


def test_corpus_sections_lists_each_section_once() -> None:
    assert len(corpus_sections(CHUNKS)) == 12


def test_listing_modules_never_touch_the_retriever() -> None:
    for rel in ("scripts/list_corpus_sections.py", "src/legallens/evaluation/gold_retrieval.py"):
        tree = ast.parse((ROOT / rel).read_text())
        names = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        banned = ("pipeline", "adapters", "retrieval_eval", "stages.retrieve")
        assert not [n for n in names if any(b in n for b in banned)]


def hits(*ids: str) -> list[ScoredChunk]:
    return [ScoredChunk(chunk_id=i, score=1.0) for i in ids]


def test_multiple_chunks_of_a_section_count_once_and_gold_is_fractional() -> None:
    gold = [GoldQuery("q", "t", frozenset({(ACT, "1"), (ACT, "2")}))]
    res = hits("s1-0", "s1-1", "s2-0")
    m = ev.score_arm(lambda q: res, gold, BY_ID, 5)
    assert m["R@1"][0] == 0.5 and m["R@3"][0] == 1.0  # s1-1 adds nothing; s2 is section rank 2
    assert m["MRR"][0] == 1.0


def test_headline_recall_uses_final_k_chunks_and_top10_is_secondary() -> None:
    gold = [GoldQuery("q", "t", frozenset({(ACT, "3")}))]
    res = hits("s1-0", "s1-1", "s2-0", "s2-1", "s2-1", "s3-0")  # gold is the 6th chunk
    m = ev.score_arm(lambda q: res, gold, BY_ID, 5)
    assert m["R@5_headline"][0] == 0.0 and m["R@5_top10_secondary"][0] == 1.0
    assert m["MRR"][0] == pytest.approx(1 / 3)


def test_no_gold_section_retrieved_scores_zero() -> None:
    gold = [GoldQuery("q", "t", frozenset({(ACT, "9")}))]
    m = ev.score_arm(lambda q: [], gold, BY_ID, 5)
    assert all(v[0] == 0.0 for v in m.values())


def test_bootstrap_is_deterministic_and_paired() -> None:
    a = resample_indices(30, 42)
    assert a.shape == (1000, 30) and (a == resample_indices(30, 42)).all()
    assert not (a == resample_indices(30, 43)).all()
    v = np.linspace(0, 1, 30)
    mean, lo, hi = mean_ci(v, a)
    assert lo <= mean <= hi
    assert paired_diff_ci(v, v, a) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        paired_diff_ci(v, v[:5], a)


def test_ci_narrows_with_more_queries() -> None:
    rng = np.random.default_rng(0)
    small, large = (rng.integers(0, 2, n).astype(float) for n in (20, 400))
    cis = [mean_ci(x, resample_indices(len(x), 42)) for x in (small, large)]
    assert cis[1][2] - cis[1][1] < cis[0][2] - cis[0][1]


def fake_arms(good: set[str]) -> dict[str, ev.Retrieve]:
    def make(arm: str) -> ev.Retrieve:
        return lambda q: hits("s1-0", "s2-0") if arm in good else hits("s9-0")

    return {arm: make(arm) for arm in ev.ARMS}


def test_evaluate_reports_every_arm_and_paired_differences() -> None:
    gold = [GoldQuery(f"q{i}", "t", frozenset({(ACT, "1")})) for i in range(6)]
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    rows = ev.evaluate(fake_arms({"hybrid_rerank", "hybrid"}), gold, BY_ID, settings)
    arms = {r.arm for r in rows if r.kind == "arm"}
    assert arms == set(ev.ARMS) and all(r.n == 6 for r in rows)
    diffs = [r for r in rows if r.kind == "paired_diff"]
    assert len(diffs) == 2 * 4 and {r.metric for r in diffs} == {"R@5_headline", "MRR"}
    vs_hybrid = [r for r in diffs if r.vs_arm == "hybrid"]
    assert all(r.value == 0.0 for r in vs_hybrid)
    vs_bm25 = next(r for r in diffs if r.vs_arm == "bm25_only" and r.metric == "MRR")
    assert vs_bm25.value == 1.0 and vs_bm25.ci_low == 1.0


def test_final_k_guard() -> None:
    s = Settings(_env_file=None, retrieval_eval_final_k=5)  # type: ignore[call-arg]
    with pytest.raises(GoldRetrievalError):
        ev.evaluate(fake_arms(set()), [GoldQuery("q", "t", frozenset({(ACT, "1")}))], BY_ID, s)


def test_csv_and_markdown_outputs(tmp_path: Path) -> None:
    gold = [GoldQuery(f"q{i}", "SECRET-QUERY", frozenset({(ACT, "1")})) for i in range(4)]
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    rows = ev.evaluate(fake_arms({"hybrid_rerank"}), gold, BY_ID, s)
    rep.write_csv(tmp_path / "r.csv", rows, ("h1", "h2"))
    rep.write_markdown(tmp_path / "r.md", rows, ev.notes(s, 4, 0, ("h1", "h2")))
    lines = (tmp_path / "r.csv").read_text().splitlines()
    assert lines[0].split(",") == rep.FIELDS and lines[1].endswith("h1,h2")
    assert any(ln.startswith("paired_diff,hybrid_rerank,bm25_only,MRR,4,") for ln in lines)
    md = (tmp_path / "r.md").read_text()
    assert "n = 4" in md and "headline" in md and "secondary" in md and "Paired difference" in md
    assert "SECRET-QUERY" not in md + "\n".join(lines)


def test_retrieval_suite_needs_gold_and_stops_on_a_missing_file(tmp_path: Path) -> None:
    from legallens.evaluation.run import main

    with pytest.raises(SystemExit):
        main(["--suite", "retrieval"])
    assert main(["--suite", "retrieval", "--gold", str(tmp_path / "none.jsonl")]) == 1
