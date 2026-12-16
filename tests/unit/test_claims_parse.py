import json

from legallens.stages.claims.parse import (
    MAX_CLAIM_TOKENS,
    build_prompt,
    parse_claims,
    split_sentences,
)

SUMMARY = "A pays B. B delivers goods within 10 days."


def test_prompt_slot() -> None:
    assert build_prompt("x {summary} y", "S {z}") == "x S {z} y"


def test_valid_json_list_is_used_and_deduplicated() -> None:
    raw = json.dumps(["A pays B.", " A  pays B. ", "B delivers goods."])
    parsed = parse_claims(raw, SUMMARY)
    assert parsed.claims == ("A pays B.", "B delivers goods.")
    assert parsed.used_fallback is False


def test_code_fence_and_chatter_around_the_list_are_tolerated() -> None:
    raw = 'Here you go:\n```json\n["A pays B."]\n```\nDone'
    assert parse_claims(raw, SUMMARY).claims == ("A pays B.",)


def test_bad_output_falls_back_to_one_claim_per_sentence() -> None:
    too_long = json.dumps(["word " * (MAX_CLAIM_TOKENS + 1)])
    for raw in ("not json", "[1, 2]", "[]", '[""]', '{"a": 1}', too_long, "["):
        parsed = parse_claims(raw, SUMMARY)
        assert parsed.claims == ("A pays B.", "B delivers goods within 10 days.")
        assert parsed.used_fallback is True


def test_split_sentences_keeps_decimals_together() -> None:
    assert split_sentences("Fee is 1.5 percent. Paid monthly.") == (
        "Fee is 1.5 percent.",
        "Paid monthly.",
    )
    assert split_sentences("") == ()
