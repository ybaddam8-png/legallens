import json

import pytest
import structlog

from legallens.domain.models import Clause, Span
from legallens.obs.logging import configure_logging, redact_text

CONTRACT = "The Company shall deliver the Products within thirty days of the order date."


def test_text_keys_and_long_strings_are_digested() -> None:
    event = {"event": "x", "clause_id": "c1", "text": "hi", "note": CONTRACT}
    out = redact_text(None, "info", event)
    assert out["clause_id"] == "c1"
    assert out["text"].startswith("<redacted len=2 ")
    assert "Products" not in json.dumps(out)


def test_short_prose_is_digested_but_ids_and_hashes_pass() -> None:
    sha = "a" * 64
    event = {"event": "x", "clause_id": "c1", "sha": sha, "note": "pay in 30 days"}
    out = redact_text(None, "info", event)
    assert (out["clause_id"], out["sha"]) == ("c1", sha)
    assert out["note"].startswith("<redacted")


def test_nested_values_are_digested() -> None:
    out = redact_text(None, "info", {"event": "x", "claims": [{"claim_text": "short"}]})
    assert "short" not in json.dumps(out)


def test_logged_json_and_model_repr_hide_contract_text(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    clause = Clause(id="c1", span=Span(start=0, end=len(CONTRACT)), text=CONTRACT)
    structlog.get_logger().info("segmented", clause=repr(clause), n=1, body=CONTRACT)
    err = capsys.readouterr().err
    assert "Products" not in err
    assert json.loads(err)["n"] == 1
