"""Dev-only diagnostic of the two V2 candidate verifiers (descriptive; changes no threshold).

Scores the recorded dev claims with one MiniCheck model (docs/v2_preregistration.md), using
MiniCheck's native chunking on the whole clause, and prints AUC-ROC, AUC-PR (average precision)
and unsupported precision at fixed recall for the score 1 - P(supported). Writes id, gold and
P(supported) per claim to results/ (ids and numbers only). Reuses the dev-only guards of
diagnose_verifier_dev.py; they run before the model is built. Scoring is offline: the model
snapshot must already be cached at the revision pinned in configs/models.lock.yaml.
"""

import argparse
import csv
import json
import os
import sys
from collections.abc import Callable, Sequence
from importlib import metadata
from pathlib import Path

import nltk
import yaml
from diagnose_verifier_dev import (
    DEV,
    EVAL,
    curve_metrics,
    format_metrics,
    refuse_eval,
    require_dev,
    sha256,
)

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import LOCK, THRESHOLDS, pinned_revision, read_claims
from legallens.stages.verify.thresholds import load_config
from legallens.stages.verify.windows import split_sentences

CACHE = ROOT / "models" / "minicheck"
MINICHECK_COMMIT = "b58b9fa69acbd1015ec970fa65dd752413a053d2"
REPOS = {
    "flan-t5-large": "lytang/MiniCheck-Flan-T5-Large",
    "deberta-v3-large": "lytang/MiniCheck-DeBERTa-v3-Large",
}
NLTK_DATA = ("tokenizers/punkt", "tokenizers/punkt_tab")

SupportScorer = Callable[[str, str], float]  # (clause, claim) -> P(supported)


def require_punkt(find: Callable[[str], object] = nltk.data.find) -> None:
    """minicheck downloads punkt at import when it is missing; refuse instead."""
    for name in NLTK_DATA:
        try:
            find(name)
        except LookupError:
            raise VerifierConfigError(f"refusing: NLTK data {name} is not installed") from None


def require_minicheck_commit() -> str:
    raw = metadata.distribution("minicheck").read_text("direct_url.json") or "{}"
    commit = str(json.loads(raw).get("vcs_info", {}).get("commit_id", ""))
    if commit != MINICHECK_COMMIT:
        raise VerifierConfigError(f"refusing: minicheck commit {commit or 'unknown'} is not pinned")
    return commit


def require_snapshot(repo: str, lock: Path = LOCK, cache: Path = CACHE) -> str:
    """The cached refs/main (what minicheck loads) must be the pinned revision."""
    pinned = str(yaml.safe_load(lock.read_text())["models"].get(repo, ""))
    folder = cache / f"models--{repo.replace('/', '--')}"
    ref = folder / "refs" / "main"
    cached = ref.read_text().strip() if ref.exists() else ""
    if not pinned or cached != pinned or not (folder / "snapshots" / pinned).is_dir():
        raise VerifierConfigError(f"refusing: cached {repo} is not the pinned revision")
    return pinned


def build_scorer(model_name: str, find: Callable[[str], object] = nltk.data.find
                 ) -> SupportScorer:
    """All checks pass before minicheck is imported; then fp32, batch size 1."""
    require_punkt(find)
    print(f"minicheck commit={require_minicheck_commit()}")
    print(f"model={REPOS[model_name]} revision={require_snapshot(REPOS[model_name])}")
    from minicheck.minicheck import MiniCheck

    mc = MiniCheck(model_name=model_name, batch_size=1, cache_dir=str(CACHE))
    mc.model.model.float()
    print(f"dtype={mc.model.model.dtype}")

    def score(clause: str, claim: str) -> float:
        _, probs, _, _ = mc.score(docs=[clause], claims=[claim])  # chunk text is discarded
        return float(probs[0])

    return score


def peak_vram() -> str:
    import torch

    if not torch.cuda.is_available():
        return "peak_vram=n/a (cpu)"
    return f"peak_vram_mib={torch.cuda.max_memory_allocated() / 2**20:.0f}"


def write_scores(out: Path, ids: Sequence[str], y: Sequence[int], p: Sequence[float]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "unsupported", "p_supported"])
        w.writerows(zip(ids, y, p, strict=True))


def diagnose(dev_path: Path, eval_path: Path, thresholds: Path,
             make_scorer: Callable[[], SupportScorer], out: Path) -> list[str]:
    """Guards run before the scorer (and so the model) is built."""
    data = dev_path.read_bytes()
    rows = read_claims(data)
    refuse_eval(data, rows, eval_path)
    require_dev(data, rows, load_config(thresholds, pinned_revision()))
    kept = [r for r in rows if r.label != "skip"]
    score = make_scorer()
    p = [score(r.clause_text, r.claim_text) for r in kept]
    y = [int(r.label == "unsupported") for r in kept]
    multi = sum(len(split_sentences(r.claim_text)) > 1 for r in kept)
    write_scores(out, [r.id for r in kept], y, p)
    return [
        f"n={len(y)} unsupported={sum(y)} supported={len(y) - sum(y)} "
        f"skip={len(rows) - len(kept)} base_rate={sum(y) / len(y):.3f} "
        f"multi_sentence_claims={multi}",
        format_metrics("score 1-p_supported", curve_metrics(y, [1.0 - v for v in p])),
        peak_vram(),
        f"wrote {out.name} ({len(y)} rows: id, unsupported, p_supported)",
    ]


def run(dev_path: Path, eval_path: Path, thresholds: Path,
        make_scorer: Callable[[], SupportScorer], out: Path) -> int:
    before = sha256(thresholds.read_bytes())
    print(f"thresholds sha256 before={before}")
    lines = diagnose(dev_path, eval_path, thresholds, make_scorer, out)
    after = sha256(thresholds.read_bytes())
    print(f"thresholds sha256 after={after}")
    if after != before:
        raise VerifierConfigError("thresholds file changed during the run")
    print("\n".join(lines))
    return 0


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=sorted(REPOS))
    p.add_argument("--dev", type=Path, default=DEV)
    args = p.parse_args()
    out = ROOT / "results" / f"verifier_v2_dev_{args.model}.csv"
    try:
        return run(args.dev, EVAL, THRESHOLDS, lambda: build_scorer(args.model), out)
    except (VerifierConfigError, OSError) as exc:
        print(f"STOP: {exc}")
    except ValueError as exc:  # pydantic messages can echo row text; print the type only
        print(f"STOP: {type(exc).__name__}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
