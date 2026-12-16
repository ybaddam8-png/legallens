"""Window every frozen pool clause with the real tokenizer; report counts and ids only.

Scores nothing. Premise windows over the pair budget (512 - 3 - claim reserve) are listed.
"""

import json
import sys

from transformers import AutoTokenizer

from legallens.config.settings import ROOT
from legallens.evaluation.gold_pool import load_pool
from legallens.evaluation.verify import NLI_DIR
from legallens.stages.verify import windows as w

GOLD = ROOT / "data" / "gold"
BUDGET = w.MAX_PAIR_WORDPIECES - w.SPECIAL_TOKENS - w.CLAIM_RESERVE


def main() -> int:
    window = json.loads((ROOT / "configs" / "verifier_window.json").read_text())["window_words"]
    pool = load_pool(GOLD / "claim_pool.jsonl", GOLD / "claim_pool.sha256")
    clauses = {(r.contract_id, r.clause_id): r for r in pool.rows}
    tok = AutoTokenizer.from_pretrained(str(NLI_DIR), local_files_only=True)
    split_ids, over = [], []
    n_windows = 0
    for r in clauses.values():
        wins = w.make_windows(r.clause_text, window)
        n_windows += len(wins)
        if len(wins) > 1:
            split_ids.append(r.clause_sha256[:12])
        lens = [len(ids) for ids in tok(list(wins), add_special_tokens=False)["input_ids"]]
        over += [(r.clause_sha256[:12], n) for n in lens if n > BUDGET]
    print(f"window_words={window} budget={BUDGET} clauses={len(clauses)} windows={n_windows}")
    print(f"clauses split into 2+ windows: {len(split_ids)} ids={sorted(split_ids)}")
    print(f"windows over {BUDGET} wordpieces: {len(over)} {sorted(over)}")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
