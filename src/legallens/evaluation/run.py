import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import structlog
from jsonschema import Draft202012Validator

from legallens.adapters.budget import BudgetGuard
from legallens.adapters.llm_cache import CachedLLM, LLMCache
from legallens.config.settings import ROOT, Settings, load_settings
from legallens.domain.errors import (
    CacheMissError,
    GoldRetrievalError,
    PoolIntegrityError,
    RegCorpusError,
    RegenLabelError,
    VerifierConfigError,
)
from legallens.domain.models import LLMRequest
from legallens.obs.logging import configure_logging

SEED = ROOT / "data" / "gold" / "seed" / "claims.jsonl"
SCHEMA = ROOT / "data" / "gold" / "schema" / "claims.schema.json"
MIN_ITEMS, MIN_CONTRACTS, MIN_UNSUPPORTED = 10, 3, 4

log = structlog.get_logger()
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_DUR = re.compile(r"(\d+)\)?[\s-]*(day|week|month|year)s?\b", re.I)


def _norm(text: str) -> str:
    return " ".join(text.split())


def _has_token(text: str, token: str) -> bool:
    return re.search(rf"(?<![\w.]){re.escape(token)}(?!\w)", _norm(text)) is not None


def _contains(text: str, token: str) -> bool:
    """Token as a duration ('10 years' matches 'ten (10) years') or as a bare number."""
    wanted = _durations(token)
    return wanted <= _durations(text) if wanted else _has_token(text, token)


def _durations(text: str) -> set[tuple[str, str]]:
    return {(m.group(1), m.group(2).lower()) for m in _DUR.finditer(_norm(text))}


def load_seed(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_schema(items: list[dict[str, Any]], schema: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(schema)
    return [str(i.get("id", f"#{n}")) for n, i in enumerate(items) if not validator.is_valid(i)]


def check_counts(items: list[dict[str, Any]]) -> list[str]:
    """Aggregate gates; names the failed gate, never item text."""
    unsupported = sum(i["label"] == "unsupported" for i in items)
    gates = {
        "min_items": len(items) >= MIN_ITEMS,
        "min_contracts": len({i["contract_id"] for i in items}) >= MIN_CONTRACTS,
        "min_unsupported": unsupported >= MIN_UNSUPPORTED,
        "all_smoke_only": all(i.get("smoke_only") is True for i in items),
    }
    return [name for name, ok in gates.items() if not ok]


def _mutation_ok(item: dict[str, Any]) -> bool:
    claim, clause = item["claim_text"], item["clause_text"]
    if item["label"] == "supported":
        return set(_NUM.findall(claim)) <= set(_NUM.findall(_norm(clause))) and _durations(
            claim
        ) <= _durations(clause)
    if item["mutation"] in ("number", "duration"):
        token = item["altered_token"]
        return _contains(claim, token) and not _contains(clause, token)
    return True


def check_mutations(items: list[dict[str, Any]]) -> list[str]:
    return [i["id"] for i in items if not _mutation_ok(i)]


def check_replay(settings: Settings) -> list[str]:
    """Replay is cache-only: an empty cache raises CacheMissError and charges nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        budget = BudgetGuard(
            settings.max_calls_per_job, settings.daily_call_budget, Path(tmp) / "budget.sqlite"
        )
        llm = CachedLLM(LLMCache(Path(tmp) / "llm"), budget)
        try:
            llm.generate(LLMRequest(prompt="replay-probe", model="probe"))
        except CacheMissError:
            return [] if budget.job_calls == 0 else ["replay_charged_budget"]
        return ["replay_did_not_miss"]


def run_smoke() -> int:
    items = load_seed(SEED)
    failures = {"schema": check_schema(items, json.loads(SCHEMA.read_text()))}
    if not failures["schema"]:  # later checks index fields the schema guarantees
        failures["counts"] = check_counts(items)
        failures["mutations"] = check_mutations(items)
    failures["replay"] = check_replay(load_settings())
    failed = {k: v for k, v in failures.items() if v}
    log.info("smoke_result", items=len(items), failures=failed)
    if failed:
        print(f"smoke FAILED: {failed}")
        return 1
    labels = [i["label"] for i in items]
    contracts = len({i["contract_id"] for i in items})
    print(
        f"smoke OK: {len(items)} items, {contracts} contracts, "
        f"{labels.count('supported')} supported, {labels.count('unsupported')} unsupported"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="legallens.evaluation.run")
    parser.add_argument("--suite", required=True, choices=["smoke", "verify", "retrieval", "regen"])
    parser.add_argument("--replay", action="store_true", help="smoke only; cache only, no network")
    parser.add_argument("--claims", type=Path, help="verify only: gold claims JSONL")
    parser.add_argument("--gold", type=Path, help="retrieval only: gold queries JSONL")
    parser.add_argument("--annotator", help="regen only: primary annotator of the label files")
    args = parser.parse_args(argv)
    configure_logging()
    if args.suite == "retrieval":
        if args.gold is None:
            parser.error("--suite retrieval needs --gold PATH")
        return run_retrieval_suite(args.gold)
    if args.suite == "regen":
        if not args.replay or not args.annotator:
            parser.error("--suite regen needs --replay and --annotator NAME")
        return run_regen_suite(args.annotator)
    if args.suite == "verify":
        if args.claims is None:
            parser.error("--suite verify needs --claims PATH")
        return run_verify_suite(args.claims)
    if not args.replay:
        parser.error("live mode is not built; pass --replay")
    return run_smoke()


def run_retrieval_suite(gold: Path) -> int:
    from legallens.evaluation.retrieval_eval import run_retrieval

    try:
        return run_retrieval(gold)
    except (GoldRetrievalError, RegCorpusError, FileNotFoundError) as exc:
        print(f"STOP: {exc}")
        return 1


def run_regen_suite(annotator: str) -> int:
    from legallens.evaluation.regen_run import run_regen

    try:
        return run_regen(annotator)
    except (RegenLabelError, VerifierConfigError, PoolIntegrityError, CacheMissError) as exc:
        print(f"STOP: {type(exc).__name__}: {exc}")
        return 1


def run_verify_suite(claims: Path) -> int:
    from legallens.evaluation.verify import run_verify

    try:
        return run_verify(claims)
    except VerifierConfigError as exc:
        print(f"STOP: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
