import hashlib
import json
import sys
from pathlib import Path

import pytest

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import THRESHOLDS
from tests.fixtures.cuad import load_script

sys.path.insert(0, str(ROOT / "scripts"))  # the script imports the diagnostics' helpers
v3 = load_script("diagnose_v3_combiner_dev")
SECRET = "Zebracorn indemnifies Quokka"
N_CLAUSES = 10  # two claims per clause (one of each class) plus one skip


def dev_lines() -> list[str]:
    lines = []
    for c in range(N_CLAUSES):
        for j, label in enumerate(("supported", "unsupported")):
            lines.append(json.dumps({"id": f"d{c}{j}", "clause_text": f"{SECRET} clause {c}.",
                                     "claim_text": f"{SECRET} claim {c}{j}.", "label": label}))
    lines.append(json.dumps({"id": "skip1", "clause_text": f"{SECRET} x.",
                             "claim_text": f"{SECRET} y.", "label": "skip"}))
    return lines


def scored() -> list[tuple[str, int]]:
    return [(f"d{c}{j}", j) for c in range(N_CLAUSES) for j in (0, 1)]


def write_csvs(tmp_path: Path, rows: list[tuple[str, int]]) -> tuple[Path, Path]:
    v1 = ["id,unsupported,e,k"] + [f"{i},{u},{0.2 + 0.03 * n - 0.4 * u},{0.1 + 0.3 * u}"
                                   for n, (i, u) in enumerate(rows)]
    t5 = ["id,unsupported,p_supported"] + [f"{i},{u},{0.8 - 0.5 * u + 0.01 * n}"
                                          for n, (i, u) in enumerate(rows)]
    (tmp_path / "v1.csv").write_text("\n".join(v1) + "\n")
    (tmp_path / "t5.csv").write_text("\n".join(t5) + "\n")
    return tmp_path / "v1.csv", tmp_path / "t5.csv"


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    dev = tmp_path / "dev.jsonl"
    dev.write_text("\n".join(dev_lines()) + "\n")
    body = json.loads(THRESHOLDS.read_text())
    body["dev"].update(sha256=hashlib.sha256(dev.read_bytes()).hexdigest(),
                       claim_ids=[i for i, _ in scored()] + ["skip1"],
                       n_supported=N_CLAUSES, n_unsupported=N_CLAUSES, n_skip=1)
    th = tmp_path / "th.json"
    th.write_text(json.dumps(body))
    return (dev, *write_csvs(tmp_path, scored()), th)


def test_run_prints_metrics_only(files: tuple[Path, Path, Path, Path],
                                 capsys: pytest.CaptureFixture[str]) -> None:
    assert v3.run(*files) == 0
    out = capsys.readouterr().out
    assert "n=20 unsupported=10 supported=10 base_rate=0.500 clauses=10" in out
    assert out.count("fold ") == 5
    for key in ("auc_roc=", "auc_pr_ap=", "p@r0.5=", "p@r0.7=", "1-e=", "k=", "1-p_supported="):
        assert key in out
    assert "Zebracorn" not in out and "coef" not in out and "threshold" not in out


def test_run_is_deterministic(files: tuple[Path, Path, Path, Path],
                              capsys: pytest.CaptureFixture[str]) -> None:
    v3.run(*files)
    first = capsys.readouterr().out
    v3.run(*files)
    assert capsys.readouterr().out == first


def test_folds_never_share_a_clause(files: tuple[Path, Path, Path, Path]) -> None:
    x, _, keys = v3.load_inputs(*files)
    folds = v3.split_folds(x, keys)
    seen = [{keys[i] for i in te} for _, te in folds]
    assert len(folds) == 5 and sum(len(s) for s in seen) == len(set(keys))


def test_eval_hash_is_refused(files: tuple[Path, Path, Path, Path],
                              monkeypatch: pytest.MonkeyPatch) -> None:
    dev, v1, t5, th = files
    for target in (dev, v1, t5):
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        monkeypatch.setattr(v3, "FROZEN_EVAL_SHA256", digest)
        with pytest.raises(VerifierConfigError, match="eval claims file"):
            v3.run(dev, v1, t5, th)


def test_wrong_dev_file_is_refused(files: tuple[Path, Path, Path, Path]) -> None:
    dev, v1, t5, th = files
    dev.write_text("\n".join(dev_lines()[:-1]) + "\n")
    with pytest.raises(VerifierConfigError, match="dev sha256"):
        v3.run(dev, v1, t5, th)


@pytest.mark.parametrize("rows", [scored()[:-1], scored() + [("e1", 0)],
                                  scored()[:-1] + [("skip1", 1)]])
def test_csv_ids_must_be_the_dev_ids(files: tuple[Path, Path, Path, Path], tmp_path: Path,
                                     rows: list[tuple[str, int]]) -> None:
    dev, _, _, th = files
    v1, t5 = write_csvs(tmp_path, rows)
    with pytest.raises(VerifierConfigError, match="refusing"):
        v3.run(dev, v1, t5, th)


def test_label_disagreement_is_refused(files: tuple[Path, Path, Path, Path],
                                       tmp_path: Path) -> None:
    dev, _, _, th = files
    rows = scored()
    rows[0], rows[1] = (rows[0][0], 1), (rows[1][0], 0)  # same counts, swapped labels
    v1, t5 = write_csvs(tmp_path, rows)
    with pytest.raises(VerifierConfigError, match="labels differ"):
        v3.run(dev, v1, t5, th)
