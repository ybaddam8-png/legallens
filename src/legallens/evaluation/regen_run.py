"""`--suite regen --replay`: the loop re-run from the cache over the frozen eval clauses."""

from pathlib import Path

import structlog

from legallens.config.settings import ROOT, load_settings
from legallens.evaluation import regen_report
from legallens.evaluation.gold_pool import load_pool, read_labels
from legallens.evaluation.regen_eval import (
    build_outcomes,
    evaluate,
    refuse_dev_claims,
    summarize,
)
from legallens.evaluation.regen_labels import label_index
from legallens.evaluation.regen_stack import load_verifier, replay_steps

GOLD = ROOT / "data" / "gold"
RESULTS = ROOT / "results"
REGEN_POOL = "regen_pool"
log = structlog.get_logger()


def run_regen(annotator: str, results: Path = RESULTS) -> int:
    settings = load_settings()
    pool = load_pool(GOLD / "claim_pool.jsonl", GOLD / "claim_pool.sha256")
    cfg, verify = load_verifier()
    refuse_dev_claims(pool.rows, cfg.dev.claim_ids)
    sources = [(pool.rows, read_labels(GOLD / f"claims_labels_{annotator}.jsonl", pool, annotator))]
    outcomes = build_outcomes(pool.rows, replay_steps(settings), verify, settings.max_regenerations)
    regen_path = GOLD / f"{REGEN_POOL}.jsonl"
    if regen_path.exists():
        regen = load_pool(regen_path, GOLD / f"{REGEN_POOL}.sha256")
        label_file = GOLD / f"{REGEN_POOL}_labels_{annotator}.jsonl"
        sources.append((regen.rows, read_labels(label_file, regen, annotator)))
    report = evaluate(outcomes, label_index(sources), settings.random_seed)
    summary = summarize(outcomes)
    results.mkdir(parents=True, exist_ok=True)
    (results / "regen_eval.csv").write_text(regen_report.to_csv(report))
    text = regen_report.to_markdown(report, summary)
    (results / "regen_eval.md").write_text(text)
    log.info("regen_eval", clauses=summary.clauses, regenerated=summary.regenerated)
    print(text)
    return 0


