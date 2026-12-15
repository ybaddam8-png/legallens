import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.fixtures.cuad import load_script
from tests.fixtures.extract import (
    EM_DASH_ACT,
    EN_DASH_ACT,
    RULES,
    RULES_DASH,
    RULES_DROP,
    RULES_STOP,
)

EM_EXPECTED = (
    "@@act: Fake Act\n@@date: 2020-01-01\n@@in_force_from: 2020-02-01\n"
    "@@section: 10\n@@heading: Fake heading ten.\nAlpha beta gamma.\n"
    "@@section: 11\n@@heading: Fake heading eleven.\nDelta epsilon zeta.\n"
    "@@section: 12\n@@heading: Fake twelve.\nEta theta.\n"
)


def ex() -> ModuleType:
    return load_script("extract_sections")


def extract(text: str, num: str, layout: Any = None) -> tuple[str, str, str, list[str]]:
    mod = ex()
    layout = layout or mod.make_layout()
    lines = mod.apply_stop(text.splitlines(), layout)
    block, dropped, ends = mod.cut(lines, mod.find_heads(lines, layout), num, layout)
    heading, body = mod.split_heading(num, mod.clean(block)[0], layout)
    return heading, body, ends, dropped


def en_layout() -> Any:
    return ex().make_layout(dash="–")


def rules_layout() -> Any:
    return ex().make_layout(RULES_DASH, RULES_DROP, RULES_STOP)


def test_en_dash_head_stops_at_chapter_line() -> None:
    heading, body, ends, _ = extract(EN_DASH_ACT, "10A", en_layout())
    assert heading == "Lorem heading one."
    assert body == "Lorem body one two three four."
    assert ends == "11"


def test_footnote_watermark_and_page_number_are_dropped() -> None:
    _, body, _, dropped = extract(EN_DASH_ACT, "11", en_layout())
    assert body == "Second body with note bracketed text. more second body."
    footnote = "1. Ins. by Act 1 of 2001, s. 2 (w.e.f. 01-01-2001)."
    for line in (footnote, "I n d i a C", "o d e", "14"):
        assert line in dropped


def test_split_head_is_found_and_ends_the_previous_block() -> None:
    heading, body, ends, _ = extract(EN_DASH_ACT, "12A", en_layout())
    assert (heading, body) == ("Split heading here.", "Split body one two.")
    assert ends == "13"


def test_wrapped_title_head_is_found() -> None:
    heading, body, ends, _ = extract(EN_DASH_ACT, "13", en_layout())
    assert heading == "Wrapped title text inside brackets continues."
    assert body == "Wrapped body."
    assert ends == "14"


def test_rule_heads_em_dash_and_hyphen_with_junk_dropped() -> None:
    heading, body, ends, _ = extract(RULES, "3", rules_layout())
    assert (heading, body) == ("Fake rule three.", "Rule three body line more rule three.")
    assert ends == "4"
    heading, body, ends, dropped = extract(RULES, "4", rules_layout())
    assert (heading, body) == ("Fake rule four.", "Rule four body hyphen tail four.")
    assert ends == "end of text"
    assert dropped == ["1330 GI/11-2A", "[ II- junk 3(i)]"]


def test_second_rule_set_is_cut_off_by_stop_line() -> None:
    with pytest.raises(SystemExit, match="2 heading lines"):
        extract(RULES, "3", ex().make_layout(RULES_DASH, RULES_DROP))
    with pytest.raises(SystemExit, match="matched 0 lines"):
        extract(RULES, "3", ex().make_layout(RULES_DASH, RULES_DROP, r"^NO SUCH LINE$"))


def test_missing_head_fails() -> None:
    with pytest.raises(SystemExit, match="0 heading lines"):
        extract(EN_DASH_ACT, "99", en_layout())


def test_footnote_block_too_long_fails() -> None:
    text = "10. Heading.—Body\n" + "1. Subs. by lorem\n" * 13 + "11. Next.—Body\n"
    with pytest.raises(SystemExit, match="footnote block too long"):
        extract(text, "10")


def test_missing_dash_fails() -> None:
    mod = ex()
    with pytest.raises(SystemExit, match="no heading/body split"):
        mod.split_heading("1", "1. Heading only", mod.make_layout())


def test_hyphen_join_is_reported() -> None:
    assert len(ex().hyphen_joins(["lorem self-", "regulating", "ipsum"])) == 1


def test_main_report_shows_drops_refs_and_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text(EN_DASH_ACT, encoding="utf-8")
    argv = ["x", str(src), str(out), "--act", "Fake Act", "--date", "2020-01-01"]
    argv += ["--in-force-from", "2020-02-01", "--dash", "–", "11", "15"]
    monkeypatch.setattr(sys, "argv", argv)
    ex().main()
    printed = capsys.readouterr().out
    assert "block ends at head: 12A" in printed
    assert "dropped: 'I n d i a C'" in printed
    assert "ref removed:" in printed
    assert "WARNING: footnote-like text left in body" in printed
    assert "@@section: 15" in out.read_text(encoding="utf-8")


def test_contract_act_layout_output_is_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text(EM_DASH_ACT, encoding="utf-8")
    argv = ["x", str(src), str(out), "--act", "Fake Act", "--date", "2020-01-01"]
    argv += ["--in-force-from", "2020-02-01", "10", "11", "12"]
    monkeypatch.setattr(sys, "argv", argv)
    ex().main()
    assert out.read_bytes() == EM_EXPECTED.encode("utf-8")
