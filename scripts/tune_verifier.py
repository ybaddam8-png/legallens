"""Tune verifier thresholds on the dev claims file (data/gold/claims_dev.jsonl by default)."""

import argparse
import sys
from pathlib import Path

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.tune_verifier import run_tune
from legallens.evaluation.verify import THRESHOLDS


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, default=ROOT / "data" / "gold" / "claims_dev.jsonl")
    args = p.parse_args()
    try:
        return run_tune(args.dev, THRESHOLDS)
    except (VerifierConfigError, ValueError, OSError) as exc:
        print(f"STOP: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
