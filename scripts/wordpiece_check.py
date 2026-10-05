"""Wordpiece length of TRAIN clauses under the legal-bert tokenizer (tokenizer only, no weights).

Pins the tokenizer revision in configs/models.lock.yaml. Exit 2 if more than 2% exceed 512.
"""

import sys

import numpy as np
import yaml
from huggingface_hub import HfApi
from prep_cuad import cuad, rehydrate
from transformers import AutoTokenizer

NAME = "nlpaueb/legal-bert-base-uncased"
LOCK = cuad.ROOT / "configs" / "models.lock.yaml"


def pinned_revision() -> str:
    lock = yaml.safe_load(LOCK.read_text()) if LOCK.exists() else {}
    models = lock.get("models", {}) if lock else {}
    if NAME not in models:
        models[NAME] = HfApi().model_info(NAME).sha
        LOCK.write_text(
            "# Pinned model revisions. legal-bert: tokenizer files only so far, no weights.\n"
            + yaml.safe_dump({"models": models}, sort_keys=True)
        )
    return str(models[NAME])


def main() -> int:
    tokenizer = AutoTokenizer.from_pretrained(NAME, revision=pinned_revision())
    texts = [r["text"] for r in rehydrate("train")]
    counts = np.array([len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]])
    over384, over512 = (counts > 384).mean(), (counts > 512).mean()
    p50, p90, p99 = (int(np.percentile(counts, q)) for q in (50, 90, 99))
    print(f"train clauses: {len(counts)}; wordpieces p50 {p50} p90 {p90} p99 {p99}")
    print(f"max {counts.max()}")
    print(f"over 384: {over384:.2%} ({(counts > 384).sum()})")
    print(f"over 512: {over512:.2%} ({(counts > 512).sum()})")
    if over512 > 0.02:
        print("STOP: more than 2% exceed 512; segmenter limits need a decision")
        return 2
    print("max_len=512 for classifier training" if over384 > 0.05 else "384 holds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
