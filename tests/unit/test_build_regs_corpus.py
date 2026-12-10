import json
import re
from pathlib import Path
from types import ModuleType

import pytest

from legallens.domain.errors import RegCorpusError, RegParseError
from tests.fixtures.cuad import load_script
from tests.fixtures.regs import ACT, OTHER_ACT, reg_line


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    if rows:
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def _setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: list[dict[str, object]],
    second: list[dict[str, object]],
) -> tuple[ModuleType, Path]:
    regs = tmp_path / "regs"
    regs.mkdir()
    _write(regs / "a.jsonl", first)
    _write(regs / "b.jsonl", second)
    module = load_script("build_regs_corpus")
    monkeypatch.setattr(module, "REGS_DIR", regs)
    monkeypatch.setattr(module, "CHUNKS_PATH", regs / "chunks.jsonl")
    monkeypatch.setattr(module, "MAX_TOKENS", 250)
    return module, regs


def _chunks(regs: Path) -> list[dict[str, object]]:
    text = (regs / "chunks.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


def test_build_writes_sorted_chunks_and_prints_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module, regs = _setup(
        tmp_path,
        monkeypatch,
        [reg_line(section="2")],
        [reg_line(act=OTHER_ACT, section="1")],
    )
    assert module.main() == 0
    out = capsys.readouterr().out
    chunks = _chunks(regs)
    assert [chunk["act"] for chunk in chunks] == [OTHER_ACT, ACT]
    assert f"{ACT}: 1 sections, 1 chunks" in out
    assert f"{OTHER_ACT}: 1 sections, 1 chunks" in out
    assert re.search(r"chunks sha256: [0-9a-f]{64}", out) is not None


def test_sections_sort_numerically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, regs = _setup(
        tmp_path,
        monkeypatch,
        [reg_line(section="10"), reg_line(section="2")],
        [],
    )
    assert module.main() == 0
    assert [chunk["section"] for chunk in _chunks(regs)] == ["2", "10"]


def test_rerun_is_stable_and_ignores_its_own_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module, regs = _setup(tmp_path, monkeypatch, [reg_line()], [])
    assert module.main() == 0
    first = capsys.readouterr().out
    assert module.main() == 0
    second = capsys.readouterr().out
    assert first == second and len(_chunks(regs)) == 1


def test_duplicate_act_section_pair_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, _ = _setup(tmp_path, monkeypatch, [reg_line()], [reg_line()])
    with pytest.raises(RegCorpusError, match="duplicate \\(act, section\\)"):
        module.main()


def test_duplicate_chunk_ids_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, _ = _setup(
        tmp_path,
        monkeypatch,
        [reg_line(act=ACT, section="1")],
        [reg_line(act="test-act", section="1")],
    )
    with pytest.raises(RegCorpusError, match="duplicate chunk_id"):
        module.main()


def test_empty_regs_dir_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module, _ = _setup(tmp_path, monkeypatch, [], [])
    with pytest.raises(RegCorpusError, match="no input"):
        module.main()


def test_malformed_line_names_the_file_and_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = reg_line()
    del row["date"]
    module, _ = _setup(tmp_path, monkeypatch, [row], [])
    with pytest.raises(RegParseError, match="a.jsonl line 1"):
        module.main()
