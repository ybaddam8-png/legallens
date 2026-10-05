"""Regenerate data/splits/cuad_split.json deterministically (split by contract, never by clause).

Prints counts only; never contract ids or text from the train/val/test lists.
"""

import collections
import glob
import json
import re
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from sklearn.model_selection import train_test_split

from legallens.stages.classify.prep_cuad import Answers, category_of

ROOT = Path(__file__).resolve().parents[1]
CUAD_GLOB = str(ROOT / "data/cuad/hf/theatticusproject___cuad-qa/default/0.0.0/*/")
SEED_CLAIMS = ROOT / "data/gold/seed/claims.jsonl"
OUT = ROOT / "data/splits/cuad_split.json"
DATASET = "theatticusproject/cuad-qa"
REVISION_PREFIX = "d9c4ee0"
RNG_SEED = 42
STRATUM_MIN = 10  # types with fewer contracts pool into "other"
NOTE = (
    "Strata come from the title suffix after the last '-' (lowercased, leading 'NN.N_' and "
    "trailing digits stripped). They are NOT CUAD's official 25 contract types; CUAD has no "
    "contract-type field. Types with fewer than strata_min contracts are pooled as 'other'. "
    "Contract id = CUAD title. seed_contracts are smoke-only and excluded from train/val/test "
    "and from the future 240-claim gold set."
)


def cuad_dir() -> Path:
    dirs = [p for p in map(Path, glob.glob(CUAD_GLOB)) if p.is_dir()]
    if len(dirs) != 1 or not dirs[0].name.startswith(REVISION_PREFIX):
        raise SystemExit(f"expected one CUAD dir with revision {REVISION_PREFIX}*, got {dirs}")
    return dirs[0]


def _tables() -> list[pa.Table]:
    files = sorted(cuad_dir().glob("cuad-qa-*.arrow"))
    return [pa.ipc.open_stream(pa.memory_map(str(f))).read_all() for f in files]


def read_titles() -> list[str]:
    return sorted({t for table in _tables() for t in table.column("title").to_pylist()})


def read_contract(title: str) -> str:
    for table in _tables():
        hit = table.filter(pc.equal(table.column("title"), title))
        if hit.num_rows:
            return str(hit.column("context")[0].as_py())
    raise KeyError("contract not found")


def read_contracts(titles: set[str]) -> dict[str, tuple[str, Answers]]:
    """title -> (raw context, answers). Only rows of `titles` are read; others are never loaded.

    Every category seen for a contract is a key (possibly with no spans); identical spans are
    deduplicated; a contract split across arrow files is merged.
    """
    out: dict[str, tuple[str, Answers]] = {}
    for table in _tables():
        rows = [i for i, t in enumerate(table.column("title").to_pylist()) if t in titles]
        picked = table.select(["title", "question", "answers"]).take(rows).to_pylist()
        for i, row in zip(rows, picked, strict=True):
            if row["title"] not in out:
                out[row["title"]] = (str(table.column("context")[i].as_py()), {})
            spans = out[row["title"]][1].setdefault(category_of(row["question"]), [])
            ans = row["answers"]
            for start, text in zip(ans["answer_start"], ans["text"], strict=True):
                if (start, len(text)) not in spans:
                    spans.append((start, len(text)))
    return out


def stratum_of(title: str) -> str:
    suffix = title.rsplit("-", 1)[-1].strip().lower()
    return re.sub(r"\d+$", "", re.sub(r"^\d+(?:\.\d+)*_", "", suffix)).strip() or "other"


def build_manifest(
    ids: list[str], seed_contracts: list[str], revision: str, rng_seed: int = RNG_SEED
) -> dict[str, Any]:
    seeds = set(seed_contracts)
    missing = seeds - set(ids)
    if missing:
        raise ValueError(f"{len(missing)} seed contract(s) not in CUAD")
    pool = sorted(set(ids) - seeds)
    raw = {i: stratum_of(i) for i in pool}
    freq = collections.Counter(raw.values())
    strata = {i: (s if freq[s] >= STRATUM_MIN else "other") for i, s in raw.items()}
    labels = [strata[i] for i in pool]
    train, rest = train_test_split(pool, test_size=0.2, stratify=labels, random_state=rng_seed)
    val, test = train_test_split(
        rest, test_size=0.5, stratify=[strata[i] for i in rest], random_state=rng_seed
    )
    splits = {"train": sorted(train), "val": sorted(val), "test": sorted(test)}
    return {
        "dataset": DATASET,
        "revision": revision,
        "rng_seed": rng_seed,
        "strata_min": STRATUM_MIN,
        "note": NOTE,
        "counts": {**{k: len(v) for k, v in splits.items()}, "seed": len(seeds)},
        "seed_contracts": sorted(seeds),
        "stratum": {i: strata[i] for i in pool},
        **splits,
    }


def load_seed_contracts() -> list[str]:
    rows = [json.loads(line) for line in SEED_CLAIMS.read_text().splitlines() if line.strip()]
    return sorted({r["contract_id"] for r in rows})


def render(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=1, sort_keys=True) + "\n"


def main() -> int:
    manifest = build_manifest(read_titles(), load_seed_contracts(), cuad_dir().name)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(manifest))
    print(manifest["counts"], "strata:", len(set(manifest["stratum"].values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
