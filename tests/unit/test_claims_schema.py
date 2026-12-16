import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "data/gold/schema/claims.schema.json").read_text())
VALIDATOR = Draft202012Validator(SCHEMA)
BASE: dict[str, Any] = {
    "id": "x", "contract_id": "c", "clause_text": "t", "clause_span_raw": [0, 5],
    "claim_text": "k", "label": "supported", "mutation": None, "annotator": "a",
}


def _ok(**over: Any) -> bool:
    return not list(VALIDATOR.iter_errors({**BASE, **over}))


def test_seed_items_still_validate() -> None:
    for line in (ROOT / "data/gold/seed/claims.jsonl").read_text().splitlines():
        assert not list(VALIDATOR.iter_errors(json.loads(line)))


def test_generated_unsupported_needs_no_mutation_but_mutation_items_do() -> None:
    assert _ok(label="unsupported", source="generated")
    assert not _ok(label="unsupported", source="generated", mutation="number", altered_token="3")
    assert not _ok(label="unsupported", source="mutation")
    assert _ok(label="unsupported", source="mutation", mutation="party")
    assert not _ok(label="unsupported", source="mutation", mutation="number")
    assert _ok(label="unsupported", source="mutation", mutation="number", altered_token="3")


def test_seed_style_unsupported_still_needs_a_mutation() -> None:
    assert not _ok(label="unsupported", smoke_only=True)
    assert _ok(label="unsupported", smoke_only=True, mutation="negation")


def test_skip_and_the_new_fields() -> None:
    assert _ok(label="skip", source="generated", pool_claim_id="cl-1", order_seed=42, order_index=0)
    assert not _ok(label="maybe")
    assert not _ok(pool_sha256="short")
    assert _ok(pool_sha256="a" * 64, labeled_at="2026-12-16T10:00:00+00:00")
    assert not _ok(label="supported", mutation="number", altered_token="1")


@pytest.mark.parametrize("field", ["pool_claim_id", "labeled_at", "order_index"])
def test_new_fields_are_optional(field: str) -> None:
    assert field not in SCHEMA["required"]
