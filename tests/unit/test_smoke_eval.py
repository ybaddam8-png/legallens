import json
from typing import Any

import pytest

from legallens.evaluation import run

CLAUSE = "The term shall be ten (10)   years (the Term) and notice is thirty (30) days."


def _item(**over: Any) -> dict[str, Any]:
    base = {
        "id": "t1", "contract_id": "c", "clause_text": CLAUSE, "clause_span_raw": [0, len(CLAUSE)],
        "claim_text": "The term is 10 years.", "label": "supported", "mutation": None,
        "annotator": "t", "smoke_only": True,
    }
    return base | over


def _unsupported(token: str, claim: str) -> dict[str, Any]:
    return _item(id="t2", label="unsupported", mutation="duration", altered_token=token,
                 claim_text=claim)


def test_committed_seed_passes_every_check() -> None:
    items = run.load_seed(run.SEED)
    schema = json.loads(run.SCHEMA.read_text())
    assert run.check_schema(items, schema) == []
    assert run.check_counts(items) == []
    assert run.check_mutations(items) == []


def test_counts_name_the_failed_gate() -> None:
    items = [_item(id=f"s{n}") for n in range(10)]
    assert run.check_counts(items) == ["min_contracts", "min_unsupported"]


def test_supported_claim_with_foreign_number_or_duration_fails() -> None:
    assert run.check_mutations([_item()]) == []
    assert run.check_mutations([_item(claim_text="The term is 12 years.")]) == ["t1"]
    assert run.check_mutations([_item(claim_text="Notice is 30 months.")]) == ["t1"]


def test_altered_token_must_be_in_claim_and_not_in_clause() -> None:
    assert run.check_mutations([_unsupported("5 years", "The term is 5 years.")]) == []
    assert run.check_mutations([_unsupported("10 years", "The term is 10 years.")]) == ["t2"]
    assert run.check_mutations([_unsupported("5 years", "The term is long.")]) == ["t2"]


def test_failure_output_has_ids_only(capsys: pytest.CaptureFixture[str]) -> None:
    bad = _item(claim_text="The term is 12 years.")
    assert run.check_mutations([bad]) == ["t1"]
    assert CLAUSE not in capsys.readouterr().out


def test_replay_check_passes_and_live_mode_is_refused() -> None:
    assert run.check_replay(run.load_settings()) == []
    with pytest.raises(SystemExit):
        run.main(["--suite", "smoke"])
