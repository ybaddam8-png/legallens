"""Terminal labeling of the frozen claim pool, one claim at a time. Never shows the generator,
the summary or any model output. Answers are saved after every key press (resumable).

--make-subset N (run once after --freeze) writes the shared kappa subset; --subset FILE restricts
a run to it so teammates label the same claims.
"""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from legallens.config.settings import ROOT, load_settings
from legallens.domain.errors import PoolIntegrityError
from legallens.evaluation.gold_pool import LoadedPool, load_pool, read_labels, write_labels
from legallens.stages.claims import labeling as lab
from legallens.stages.claims.status import make_subset

GOLD = ROOT / "data" / "gold"
SUBSET = GOLD / "kappa_subset_ids.json"
NAME = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_POOL = "claim_pool"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotator", help="letters, digits, - and _ only")
    p.add_argument("--split", choices=("dev", "eval", "all"), default="dev")
    p.add_argument("--subset", type=Path, help="JSON with claim_ids, e.g. kappa_subset_ids.json")
    p.add_argument("--make-subset", type=int, metavar="N", help="write the shared kappa subset")
    p.add_argument("--pool", default=DEFAULT_POOL, metavar="NAME",
                   help="pool file data/gold/NAME.jsonl (+ NAME.sha256); default claim_pool")
    return p


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_subset(pool: LoadedPool, n: int, seed: int) -> int:
    picked = make_subset(pool.rows, n, seed)
    body = {
        "seed": seed, "n": n, "pool_sha256": pool.sha256,
        "per_split": {k: len(v) for k, v in picked.items()},
        "claim_ids": sorted(picked["dev"] + picked["eval"]),
    }
    text = json.dumps(body, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(text.encode()).hexdigest()
    if SUBSET.exists():
        old = hashlib.sha256(SUBSET.read_bytes()).hexdigest()
        print(f"STOP: {SUBSET.name} exists (frozen), sha256={old}")
        return 1
    SUBSET.write_text(text)
    SUBSET.with_suffix(".sha256").write_text(f"{sha}  {SUBSET.name}\n")
    print(f"{SUBSET.name}: {body['per_split']} sha256={sha}")
    return 0


def subset_ids(path: Path, pool: LoadedPool) -> set[str]:
    body = json.loads(path.read_text())
    if body.get("pool_sha256") not in pool.known:
        raise PoolIntegrityError("subset file was drawn from a different claim pool")
    return set(body["claim_ids"])


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    seed = load_settings().random_seed
    if not NAME.match(args.pool):
        print("STOP: --pool NAME takes letters, digits, - and _ only")
        return 1
    try:
        pool = load_pool(GOLD / f"{args.pool}.jsonl", GOLD / f"{args.pool}.sha256")
        if args.make_subset and args.pool != DEFAULT_POOL:
            print("STOP: --make-subset only works on the default claim pool")
            return 1
        if args.make_subset:
            return write_subset(pool, args.make_subset, seed)
        if not args.annotator or not NAME.match(args.annotator):
            print("STOP: --annotator NAME is required (letters, digits, - and _)")
            return 1
        return label(pool, args, seed)
    except PoolIntegrityError as exc:
        print(f"STOP: {exc}")
        return 1


def label(pool: LoadedPool, args: argparse.Namespace, seed: int) -> int:
    stem = "claims" if args.pool == DEFAULT_POOL else args.pool
    path = GOLD / f"{stem}_labels_{args.annotator}.jsonl"
    rows = {r.claim_id: r for r in pool.rows}
    keep = {i for i, r in rows.items() if args.split in ("all", r.split)}
    if args.subset:
        keep &= subset_ids(args.subset, pool)
    order = [i for i in lab.shuffled_order(list(rows), seed) if i in keep]
    session = lab.LabelSession(order, read_labels(path, pool, args.annotator))

    def save(answers: Mapping[str, lab.Answer]) -> None:
        meta = (pool.sha256, seed)
        write_labels(path, lab.label_rows(answers, rows, args.annotator, meta))

    def ask(prompt: str) -> str:
        try:
            return input(prompt)
        except EOFError:
            return "q"

    print(lab.REMINDER)
    print(f"{len(order)} claims in this list, {len(order) - session.pos} left")
    lab.run_labeling(session, rows, lab.Io(ask, print), save, now)
    print(f"saved {len(session.answers)} answers to {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
