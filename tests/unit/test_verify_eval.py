import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from legallens.adapters.nli_hf import label_names
from legallens.domain.errors import NLILabelError, PoolIntegrityError, VerifierConfigError
from legallens.evaluation import gold_claims as gc
from legallens.evaluation import verify as ev
from legallens.evaluation.gold_pool import freeze_pool, load_pool, read_labels, write_labels
from legallens.evaluation.tune_verifier import build_config
from legallens.stages.claims.labeling import Answer, label_rows
from legallens.stages.verify.thresholds import Thresholds, load_config
from tests.fixtures.claim_pool import pool_row


def fake_scorer(premise: str, hypothesis: str) -> dict[str, float]:
    if "good" in hypothesis:
        return {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01}
    if "bad" in hypothesis:
        return {"entailment": 0.02, "neutral": 0.08, "contradiction": 0.9}
    return {"entailment": 0.5, "neutral": 0.5, "contradiction": 0.0}


def rows(prefix: str, n: int = 4) -> list[ev.ClaimRow]:
    out = []
    for i in range(n):
        for kind, label in (("good", "supported"), ("bad", "unsupported")):
            out.append(ev.ClaimRow(id=f"{prefix}{kind}{i}", clause_text="Clause text.",
                                   claim_text=f"{kind} claim", label=label))  # type: ignore[arg-type]
    out.append(ev.ClaimRow(id=f"{prefix}skip", clause_text="C.", claim_text="vague", label="skip"))
    return out


def tuned(tmp_path: Path) -> tuple[Path, bytes, ev.VerifierConfig]:
    dev = tmp_path / "dev.jsonl"
    data = b"dev-bytes"
    dev.write_bytes(data)
    cfg = build_config(rows("d"), (dev, data), fake_scorer, "rev1", 95)
    return dev, data, cfg


def test_build_config_records_dev_hash_ids_and_counts(tmp_path: Path) -> None:
    _, data, cfg = tuned(tmp_path)
    assert cfg.dev.sha256 == hashlib.sha256(data).hexdigest()
    assert (cfg.dev.n_supported, cfg.dev.n_unsupported, cfg.dev.n_skip) == (4, 4, 1)
    assert "dskip" in cfg.dev.claim_ids and cfg.target_met and cfg.window_words == 95
    path = tmp_path / "t.json"
    path.write_text(cfg.model_dump_json())
    assert load_config(path, "rev1") == cfg
    with pytest.raises(VerifierConfigError, match="revision"):
        load_config(path, "other")


def test_eval_refuses_dev_by_hash_and_by_shared_ids(tmp_path: Path) -> None:
    dev, data, cfg = tuned(tmp_path)
    with pytest.raises(VerifierConfigError, match="dev claims file"):
        ev.refuse_dev(data, rows("x"), cfg)
    with pytest.raises(VerifierConfigError, match="dev tuning set"):
        ev.refuse_dev(b"other-bytes", rows("d"), cfg)
    ev.refuse_dev(b"other-bytes", rows("e"), cfg)


def test_evaluate_counts_skips_and_reports_confusion(tmp_path: Path) -> None:
    _, _, cfg = tuned(tmp_path)
    cfg = cfg.model_copy(update={"thresholds": Thresholds(t_high=0.8, t_low=0.2, t_contra=0.7)})
    r = ev.evaluate(rows("e"), fake_scorer, cfg)
    assert (r.n, r.n_skip, r.n_abstain, r.accuracy) == (8, 1, 0, 1.0)
    assert r.prf.recall == 1.0 and r.matrix["unsupported"]["unsupported"] == 4
    text = ev.format_report(r)
    assert "claim" not in text and "n=8 skip=1" in text


def test_read_claims_ignores_extra_fields() -> None:
    line = json.dumps({"id": "a", "clause_text": "c", "claim_text": "d", "label": "skip", "x": 1})
    assert ev.read_claims(line.encode())[0].id == "a"


def test_pinned_revision(tmp_path: Path) -> None:
    lock = tmp_path / "l.yaml"
    lock.write_text(yaml.safe_dump({"models": {ev.NLI_NAME: "abc"}}))
    assert ev.pinned_revision(lock) == "abc"
    lock.write_text(yaml.safe_dump({"models": {}}))
    with pytest.raises(VerifierConfigError):
        ev.pinned_revision(lock)


def test_label_names_reads_id2label_in_any_order() -> None:
    assert label_names({0: "CONTRADICTION", 1: "entailment", 2: "Neutral"}) == {
        0: "contradiction", 1: "entailment", 2: "neutral"
    }
    with pytest.raises(NLILabelError):
        label_names({0: "entailment", 1: "neutral"})
    with pytest.raises(NLILabelError):
        label_names({0: "entailment", 1: "neutral", 2: "not_entailment"})


def _pool(tmp_path: Path):  # type: ignore[no-untyped-def]
    pp, sp = tmp_path / "claim_pool.jsonl", tmp_path / "claim_pool.sha256"
    freeze_pool(pp, sp, [pool_row("a", "dev"), pool_row("b", "dev"), pool_row("c", "eval")])
    return load_pool(pp, sp), pp, sp


def test_export_uses_only_the_primary_annotators_labels_and_splits(tmp_path: Path) -> None:
    pool, _, _ = _pool(tmp_path)
    ans = {"a": Answer("supported", "t"), "c": Answer("unsupported", "t"), "b": Answer("skip", "t")}
    out = gc.split_rows(pool, ans, "ann1")
    assert [r["id"] for r in out["dev"]] == ["a", "b"] and [r["id"] for r in out["eval"]] == ["c"]
    assert {r["annotator"] for r in out["dev"]} == {"ann1"}
    assert all(r["pool_sha256"] == pool.sha256 for r in out["dev"])
    assert ev.read_claims(gc.dump_lines(out["dev"]).encode())[1].label == "skip"


def test_labels_from_a_foreign_pool_hash_are_refused(tmp_path: Path) -> None:
    pool, _, _ = _pool(tmp_path)
    one, rows_ = {"a": Answer("supported", "t")}, {"a": pool.rows[0]}
    good = label_rows(one, rows_, "ann1", (pool.sha256, 1))
    bad = label_rows(one, rows_, "ann1", ("f" * 64, 1))
    path = tmp_path / "claims_labels_ann1.jsonl"
    write_labels(path, good)
    assert read_labels(path, pool, "ann1")["a"].label == "supported"
    write_labels(path, bad)
    with pytest.raises(PoolIntegrityError):
        read_labels(path, pool, "ann1")


def test_agreement_drops_skips_and_counts_them() -> None:
    def answers(labels: list[str]) -> dict[str, Answer]:
        return {c: Answer(lab, "t") for c, lab in zip("wxyz", labels, strict=True)}  # type: ignore[arg-type]

    a = answers(["supported", "unsupported", "skip", "supported"])
    b = answers(["supported", "unsupported", "unsupported", "unsupported"])
    r = gc.agreement(a, b)
    assert (r.n_both, r.n_skip, r.n_used) == (4, 1, 3)
    assert r.kappa == pytest.approx(0.4)


def boot_rows() -> tuple[list[str], list[str], list[str]]:
    golds = ["unsupported", "unsupported", "supported", "supported"] * 5
    preds = ["unsupported", "abstain", "supported", "unsupported"] * 5
    return golds, preds, [f"c{i // 2}" for i in range(20)]


def test_bootstrap_ci_is_seeded_clause_level_and_matches_point_estimate() -> None:
    golds, preds, keys = boot_rows()
    ci = ev.bootstrap_ci(golds, preds, keys)
    assert ci == ev.bootstrap_ci(golds, preds, keys)
    assert set(ci) == set(ev.METRICS)
    assert ci["precision"].low <= 0.5 <= ci["precision"].high  # point precision 5/10
    assert ci["recall"].low <= 0.5 <= ci["recall"].high  # point recall 5/10
    assert ci["accuracy"].low <= 0.5 <= ci["accuracy"].high
    assert all(c.low <= c.high for c in ci.values())


def test_bootstrap_known_answer_when_every_clause_is_identical() -> None:
    golds = ["unsupported", "supported"] * 4
    preds = ["unsupported", "supported"] * 4
    ci = ev.bootstrap_ci(golds, preds, [f"c{i // 2}" for i in range(8)])
    assert all((c.low, c.high, c.n_undefined) == (1.0, 1.0, 0) for c in ci.values())


def test_bootstrap_counts_resamples_without_predicted_unsupported() -> None:
    # one clause of two has the only predicted unsupported: ~1/4 of resamples miss it
    golds = ["unsupported", "supported", "unsupported", "supported"]
    preds = ["unsupported", "supported", "supported", "supported"]
    ci = ev.bootstrap_ci(golds, preds, ["a", "a", "b", "b"])
    assert 150 < ci["precision"].n_undefined < 350
    assert ci["f1"].n_undefined >= ci["precision"].n_undefined
    assert ci["accuracy"].n_undefined == 0
    assert not np.isnan(ci["precision"].low)


def test_evaluate_ci_leaves_point_estimates_unchanged(tmp_path: Path) -> None:
    cfg = tuned(tmp_path)[2]
    rep = ev.evaluate(rows("x"), fake_scorer, cfg)
    assert rep.ci is not None and rep.n_clauses == 1 and rep.n == 8
    scored = ev.score_rows(rows("x"), fake_scorer, cfg.window_words)
    golds = [x.gold for x in scored]
    preds = [str(ev.decide(x.entail, x.contra, cfg.thresholds)) for x in scored]
    assert rep.accuracy == ev.metrics.accuracy(golds, preds)
    assert rep.prf == ev.metrics.unsupported_prf(golds, preds)
    assert "95% percentile bootstrap CI" in ev.format_report(rep)
