"""Export train/val clause text + labels for Kaggle fine-tuning: data/kaggle/{train,val}.jsonl.

Train is downsampled 3:1 with the shared downsample_zero and the config seed; val stays natural.
Never reads, builds or exports the test split. Prints counts only.
"""

import hashlib
import json
import shutil
import sys

from prep_cuad import OUT, cuad, rehydrate

from legallens.config.settings import load_settings
from legallens.stages.classify.prep_cuad import downsample_zero

KAGGLE = cuad.ROOT / "data" / "kaggle"
KEYS = ("contract_id", "clause_id", "text", "labels")


def write_rows(path_name: str, rows: list[dict[str, object]]) -> str:
    path = KAGGLE / path_name
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps({k: row[k] for k in KEYS}) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    KAGGLE.mkdir(parents=True, exist_ok=True)
    train = downsample_zero(rehydrate("train"), load_settings().random_seed)
    val = rehydrate("val")
    shutil.copy(OUT / "categories.json", KAGGLE / "categories.json")
    lines = []
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        lines.append(f"{name} rows={len(rows)} sha256={write_rows(name, rows)}")
    cats = (KAGGLE / "categories.json").read_bytes()
    lines.append(f"categories.json rows=41 sha256={hashlib.sha256(cats).hexdigest()}")
    (KAGGLE / "MANIFEST.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
