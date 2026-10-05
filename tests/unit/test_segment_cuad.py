import pytest

from legallens.domain.models import Span
from legallens.stages.ingest.normalize import normalize_text
from legallens.stages.segment.segment import MAX_TOKENS, segment
from tests.fixtures.cuad import HAS_CUAD, MANIFEST, load_manifest, split_script

pytestmark = pytest.mark.skipif(
    not (HAS_CUAD and MANIFEST.exists()), reason="CUAD or split manifest not present"
)


def test_five_train_contracts_segment_cleanly() -> None:
    """Counts only: no contract id or clause text is printed."""
    script = split_script()
    for n, contract_id in enumerate(load_manifest()["train"][:5], start=1):
        raw = script.read_contract(contract_id)
        norm = normalize_text(raw)
        clauses = segment(norm.text)
        sizes = [len(c.text.split()) for c in clauses]
        print(f"train contract {n}: {len(clauses)} clauses, tokens {min(sizes)}..{max(sizes)}")
        assert clauses and max(sizes) <= MAX_TOKENS
        for c in clauses:
            assert c.text == norm.text[c.span.start : c.span.end]
            raw_span = norm.to_raw(Span(start=c.span.start, end=c.span.end))
            assert 0 <= raw_span.start < raw_span.end <= len(raw)
