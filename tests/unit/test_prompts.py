import hashlib
from pathlib import Path

from legallens.config.prompts import PROMPTS_DIR, load_prompt


def test_loader_returns_text_and_sha_of_the_bytes(tmp_path: Path) -> None:
    (tmp_path / "p_v1.txt").write_bytes(b"hello {x}\n")
    p = load_prompt("p_v1", tmp_path)
    assert (p.name, p.text) == ("p_v1", "hello {x}\n")
    assert p.sha256 == hashlib.sha256(b"hello {x}\n").hexdigest()


def test_committed_prompts_have_their_single_slot() -> None:
    assert load_prompt("summarize_v1").text.count("{clause}") == 1
    assert load_prompt("decompose_v1").text.count("{summary}") == 1
    assert sorted(p.name for p in PROMPTS_DIR.glob("*.txt")) == [
        "decompose_v1.txt",
        "regenerate_v1.txt",
        "summarize_v1.txt",
    ]
