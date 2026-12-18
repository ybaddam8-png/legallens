import hashlib
import json
import sys
from pathlib import Path

import pytest

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import THRESHOLDS
from tests.fixtures.cuad import load_script

sys.path.insert(0, str(ROOT / "scripts"))  # the v2 script imports the v1 script's guards
diag = load_script("diagnose_verifier_v2_dev")
SECRET = "Zebracorn indemnifies Quokka"


def claim(cid: str, label: str, good: bool) -> str:
    text = f"{SECRET} {'holds' if good else 'fails'}. Second sentence."
    return json.dumps({"id": cid, "clause_text": f"{SECRET} clause.", "claim_text": text,
                       "label": label})


def fake_support(clause: str, claim_text: str) -> float:
    return 0.9 if "holds" in claim_text else 0.2


def write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, Path]:
    dev = write(tmp_path / "dev.jsonl", [claim("d1", "supported", True),
                                         claim("d2", "unsupported", False),
                                         claim("d3", "skip", True)])
    ev = write(tmp_path / "eval.jsonl", [claim("e1", "supported", True)])
    body = json.loads(THRESHOLDS.read_text())
    body["dev"]["sha256"] = hashlib.sha256(dev.read_bytes()).hexdigest()
    body["dev"]["claim_ids"] = ["d1", "d2", "d3"]
    th = tmp_path / "th.json"
    th.write_text(json.dumps(body))
    return dev, ev, th


def boom() -> object:
    raise AssertionError("scorer built")


def test_run_scores_dev_and_never_prints_or_saves_text(
    files: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dev, ev, th = files
    out = tmp_path / "scores.csv"
    assert diag.run(dev, ev, th, lambda: fake_support, out) == 0
    shown = capsys.readouterr().out
    saved = out.read_text()
    assert "n=2 unsupported=1 supported=1 skip=1 base_rate=0.500" in shown
    assert "multi_sentence_claims=2" in shown and "auc_roc=1.000" in shown
    assert saved.splitlines() == ["id,unsupported,p_supported", "d1,0,0.9", "d2,1,0.2"]
    assert "Zebracorn" not in shown + saved


def test_eval_file_is_refused_before_the_scorer_is_built(
    files: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, ev, th = files
    with pytest.raises(VerifierConfigError, match="eval claims file"):
        diag.run(ev, ev, th, boom, tmp_path / "o.csv")


def test_only_the_recorded_dev_file_is_accepted(files: tuple[Path, Path, Path],
                                                tmp_path: Path) -> None:
    dev, ev, th = files
    other = write(tmp_path / "other.jsonl", dev.read_text().splitlines()[:2])
    with pytest.raises(VerifierConfigError, match="recorded dev sha256"):
        diag.run(other, ev, th, boom, tmp_path / "o.csv")


@pytest.mark.parametrize("missing", ["tokenizers/punkt", "tokenizers/punkt_tab"])
def test_minicheck_is_not_imported_without_local_punkt(missing: str) -> None:
    def find(name: str) -> object:
        if name == missing:
            raise LookupError(name)
        return name

    sys.modules.pop("minicheck", None)
    sys.modules.pop("minicheck.minicheck", None)
    with pytest.raises(VerifierConfigError, match=missing):
        diag.build_scorer("flan-t5-large", find)
    assert "minicheck" not in sys.modules


def test_a_cached_snapshot_must_be_the_pinned_revision(tmp_path: Path) -> None:
    lock = tmp_path / "lock.yaml"
    lock.write_text("models:\n  org/m: abc\n")
    folder = tmp_path / "models--org--m"
    (folder / "refs").mkdir(parents=True)
    (folder / "snapshots" / "abc").mkdir(parents=True)
    (folder / "refs" / "main").write_text("def")
    with pytest.raises(VerifierConfigError, match="not the pinned revision"):
        diag.require_snapshot("org/m", lock, tmp_path)
    (folder / "refs" / "main").write_text("abc")
    assert diag.require_snapshot("org/m", lock, tmp_path) == "abc"
