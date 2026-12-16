import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from legallens.config.settings import Settings
from legallens.domain.errors import RegCorpusError
from legallens.pipeline.index_build import build_index, check_manifest, variant_dir
from legallens.pipeline.retrieval import HybridRetriever, RetrievalLimits, RetrievalStack
from legallens.stages.retrieve.text import indexed_chunks, indexed_text_sha256
from tests.fixtures.retrieval import FakeEmbedder, FakeLexical, FakeReranker, make_chunk

TEXTS = ["alpha one", "beta two", "gamma three", "delta four"]
VECTORS = [[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]]


def chunks_() -> list:  # type: ignore[type-arg]
    return [make_chunk(f"c{i}", section=str(i), text=t) for i, t in enumerate(TEXTS, start=1)]


def retriever(lexical: FakeLexical, reranker: FakeReranker, **limits: int) -> HybridRetriever:
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray(VECTORS, dtype=np.float32))
    stack = RetrievalStack(lexical=lexical, embedder=FakeEmbedder(), reranker=reranker,
                           index=index, chunks=chunks_())
    base = RetrievalLimits(bm25_k=3, dense_k=3, rrf_k=60, rerank_k=4, final_k=2)
    return HybridRetriever(stack, RetrievalLimits(**{**base.__dict__, **limits}))


def test_heading_helper_prefixes_text_and_keeps_ids() -> None:
    plain = chunks_()
    out = indexed_chunks(plain, True)
    assert [c.chunk_id for c in out] == [c.chunk_id for c in plain]
    assert all(c.text == f"Test heading\n{o.text}" for c, o in zip(out, plain, strict=True))
    assert indexed_chunks(plain, False) == plain
    blank = make_chunk("x").model_copy(update={"heading": "  "})
    assert indexed_chunks([blank], True)[0].text == blank.text
    assert indexed_text_sha256(out) != indexed_text_sha256(plain)


def test_reranker_sees_the_indexed_passage() -> None:
    stack_chunks = indexed_chunks(chunks_(), True)
    reranker = FakeReranker({f"Test heading\n{t}": 0.5 for t in TEXTS})
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray(VECTORS, dtype=np.float32))
    stack = RetrievalStack(lexical=FakeLexical({"q": [("c1", 1.0)]}), embedder=FakeEmbedder(),
                           reranker=reranker, index=index, chunks=stack_chunks)
    limits = RetrievalLimits(bm25_k=3, dense_k=3, rrf_k=60, rerank_k=2, final_k=2)
    HybridRetriever(stack, limits).retrieve("q")
    assert all(p.startswith("Test heading\n") for p in reranker.passages)


def test_arms_return_their_own_ranking_truncated_to_final_k() -> None:
    lexical = FakeLexical({"q": [("c4", 3.0), ("c3", 2.0), ("c1", 1.0)]})
    rr = FakeReranker({t: float(i) for i, t in enumerate(TEXTS)})
    r = retriever(lexical, rr)
    ids = lambda arm: [h.chunk_id for h in r.retrieve_arm(arm, "q")]  # noqa: E731
    assert ids("bm25_only") == ["c4", "c3"]
    assert ids("dense_only") == ["c1", "c2"]
    assert ids("hybrid") == ["c1", "c3"]  # RRF of [c4,c3,c1] and [c1,c2,c3]
    assert rr.passages == []  # no rerank arm touched the reranker
    assert ids("hybrid_rerank") == [h.chunk_id for h in r.retrieve("q")]
    assert rr.passages != []


def test_bm25_without_overlap_returns_nothing() -> None:
    assert retriever(FakeLexical({}), FakeReranker({})).retrieve_arm("bm25_only", "zzz") == ()


def build(tmp: Path, headings: bool) -> tuple[Path, dict]:  # type: ignore[type-arg]
    out = variant_dir(tmp, headings)
    expected = {"chunks_sha256": "a" * 64, "models": {"m": "rev"}}
    build_index(chunks_(), FakeEmbedder(), headings, out, expected)
    return out, expected


def test_each_variant_has_its_own_directory_and_a_checkable_manifest(tmp_path: Path) -> None:
    h, exp = build(tmp_path, True)
    t, _ = build(tmp_path, False)
    assert h != t and h.name == "headings" and t.name == "text_only"
    check_manifest(h, chunks_(), True, exp)
    manifest = json.loads((h / "manifest.json").read_text())
    assert manifest["index_headings"] is True and manifest["chunk_count"] == 4


@pytest.mark.parametrize("what", ["corpus", "variant", "models", "file", "count"])
def test_stale_index_is_refused(tmp_path: Path, what: str) -> None:
    out, exp = build(tmp_path, True)
    cs, headings = chunks_(), True
    if what == "corpus":
        exp = {**exp, "chunks_sha256": "b" * 64}
    elif what == "variant":
        headings = False
    elif what == "models":
        exp = {**exp, "models": {"m": "other"}}
    elif what == "file":
        (out / "bm25.pkl").write_bytes(b"changed")
    else:
        cs = cs[:3]
    with pytest.raises(RegCorpusError, match="stale|rebuild"):
        check_manifest(out, cs, headings, exp)


def test_missing_manifest_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RegCorpusError, match="no manifest"):
        check_manifest(tmp_path, chunks_(), True, {})


def test_settings_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.retrieval_index_headings is True and s.retrieval_eval_final_k == 10
    assert s.retrieval_final_k == 5
