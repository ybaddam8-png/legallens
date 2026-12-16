"""Measure wordpiece/whitespace ratio (DeBERTa tokenizer) over regs chunks + CUAD TRAIN clauses
and write configs/verifier_window.json. Never reads the CUAD val or test split. Counts only."""

import json
import sys

from prep_cuad import rehydrate
from transformers import AutoTokenizer

from legallens.config.settings import ROOT
from legallens.evaluation.verify import NLI_DIR, NLI_NAME, pinned_revision
from legallens.stages.verify import windows as w

OUT = ROOT / "configs" / "verifier_window.json"
CHUNKS = ROOT / "data" / "regs" / "chunks.jsonl"


def main() -> int:
    chunks = [json.loads(ln)["text"] for ln in CHUNKS.read_text().splitlines() if ln.strip()]
    clauses = [r["text"] for r in rehydrate("train")]
    tok = AutoTokenizer.from_pretrained(str(NLI_DIR), local_files_only=True)
    texts = chunks + clauses
    pieces = [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]
    stats = w.ratio_stats(pieces, [len(t.split()) for t in texts])
    window = w.window_words_for(stats.p95)
    over = sum(len(s.split()) > window for t in texts for s in w.split_sentences(t))
    body = {
        "model": NLI_NAME, "model_revision": pinned_revision(),
        "sources": {"regs_chunks": len(chunks), "cuad_train_clauses": len(clauses)},
        "ratio": stats._asdict(), "ratio_used": "p95 per text",
        "reason": "p99 (4.33) is driven by dash-run clauses and split normal clauses; "
                  "p95 chosen before any label was scored (2026-12-16)",
        "budget": {"max_pair": w.MAX_PAIR_WORDPIECES, "special": w.SPECIAL_TOKENS,
                   "claim_reserve": w.CLAIM_RESERVE},
        "window_words": window, "sentences_over_window": over,
    }
    OUT.write_text(json.dumps(body, indent=1) + "\n")
    print(json.dumps(body, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
