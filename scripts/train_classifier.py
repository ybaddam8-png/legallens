"""Fine-tune a multi-label clause classifier (41 CUAD categories). Self-contained: runs on Kaggle.

Reads <data-dir>/{train,val,categories}.* (from scripts/export_kaggle_data.py) and hashes them
directly. Writes val_probs_epoch{n}.npy as each epoch finishes, val_probs.npy (best epoch by the
val micro-F1@0.5 progress signal, rows aligned to val.jsonl) right after training, then run.json.
Thresholds and metrics are computed locally (scripts/eval_val_probs.py); this script never tunes
thresholds or sees test.
"""

import argparse
import hashlib
import json
import random
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

MAX_POS_WEIGHT = 50.0  # see pos_weights
WARMUP_RATIO = 0.1
THRESHOLD = 0.5  # progress signal only, never a reported number
DATA_FILES = ("train.jsonl", "val.jsonl", "categories.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF model id")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    # DeBERTa-v3 can be unstable under fp16 (NaN loss, overflow in attention); use --no-fp16 for it.
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--save-weights", action="store_true")
    return p.parse_args(argv)


def pos_weights(labels: np.ndarray, max_weight: float = MAX_POS_WEIGHT) -> np.ndarray:
    """Per-class negatives/positives, clipped to max_weight.

    Rare classes have a few dozen positives among ~20k clauses, so the raw ratio reaches the
    hundreds and makes BCE gradients explode (worse under fp16) and the model overfit the few
    positives. 50 still up-weights rare classes strongly. A class with no positives gets the cap;
    it carries no positive signal either way.
    """
    pos = labels.sum(axis=0)
    neg = len(labels) - pos
    return np.minimum(neg / np.maximum(pos, 1), max_weight).astype(np.float32)


def micro_f1(y: np.ndarray, probs: np.ndarray, threshold: float = THRESHOLD) -> float:
    pred = probs >= threshold
    tp = int((pred & (y == 1)).sum())
    denom = int(pred.sum() + y.sum())
    return 2 * tp / denom if denom else 0.0


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def data_hashes(data_dir: Path) -> dict[str, str]:
    return {n: hashlib.sha256((data_dir / n).read_bytes()).hexdigest() for n in DATA_FILES}


def resolve_revision(model: str) -> str:
    from huggingface_hub import HfApi

    return str(HfApi().model_info(model).sha)


def write_run(out_dir: Path, run: dict[str, Any]) -> None:
    (out_dir / "run.json").write_text(json.dumps(run, indent=1, default=str) + "\n")


def encode(tokenizer: Any, rows: list[dict[str, Any]], max_len: int) -> list[dict[str, list[int]]]:
    enc = tokenizer([r["text"] for r in rows], truncation=True, max_length=max_len)
    return [{k: enc[k][i] for k in enc} for i in range(len(rows))]


def batches(features: list[dict[str, list[int]]], tokenizer: Any, order: Any, size: int) -> Any:
    for start in range(0, len(order), size):
        idx = order[start : start + size]
        yield idx, tokenizer.pad([features[i] for i in idx], return_tensors="pt")


def predict(model: Any, features: list[dict[str, list[int]]], tokenizer: Any, size: int) -> Any:
    import torch

    device = next(model.parameters()).device
    out = np.zeros((len(features), model.config.num_labels), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for idx, batch in batches(features, tokenizer, np.arange(len(features)), size):
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            out[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def train_epoch(state: dict[str, Any], epoch: int) -> float:
    import torch

    model, args, device = state["model"], state["args"], state["device"]
    order = np.random.default_rng(args.seed + epoch).permutation(len(state["train_x"]))
    model.train()
    total, steps = 0.0, 0
    loader = batches(state["train_x"], state["tokenizer"], order, args.batch)
    for step, (idx, batch) in enumerate(loader):
        target = torch.tensor(state["train_y"][idx], device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=state["fp16"]):
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        loss = state["loss_fn"](logits.float(), target) / args.grad_accum
        state["scaler"].scale(loss).backward()
        total, steps = total + loss.item() * args.grad_accum, steps + 1
        if (step + 1) % args.grad_accum == 0 or (step + 1) * args.batch >= len(order):
            state["scaler"].unscale_(state["optimizer"])
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            state["scaler"].step(state["optimizer"])
            state["scaler"].update()
            state["scheduler"].step()
            state["optimizer"].zero_grad()
    return total / max(steps, 1)


def build_state(args: argparse.Namespace, revision: str) -> dict[str, Any]:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, val = read_rows(args.data_dir / "train.jsonl"), read_rows(args.data_dir / "val.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    train_y = np.array([r["labels"] for r in train], dtype=np.float32)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=revision, num_labels=train_y.shape[1],
        problem_type="multi_label_classification",
    )
    # transformers 5.x keeps the checkpoint dtype (deberta-v3-base is fp16);
    # GradScaler refuses fp16 params, so cast before the optimizer is built
    model = model.float()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    steps = -(-len(train) // (args.batch * args.grad_accum)) * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    fp16 = device.type == "cuda" and not args.no_fp16
    return {
        "args": args, "model": model, "tokenizer": tokenizer, "device": device, "fp16": fp16,
        "train_x": encode(tokenizer, train, args.max_len), "train_y": train_y,
        "val_x": encode(tokenizer, val, args.max_len),
        "val_y": np.array([r["labels"] for r in val], dtype=np.float32),
        "loss_fn": torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weights(train_y), device=device)
        ),
        "optimizer": optimizer,
        "scheduler": get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * steps), steps),
        "scaler": torch.amp.GradScaler(device.type, enabled=fp16),
    }


def fit(state: dict[str, Any]) -> tuple[np.ndarray, int, list[dict[str, float]]]:
    args = state["args"]
    best_probs, best_epoch, best_score, history = np.zeros(0), 0, -1.0, []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(state, epoch)
        probs = predict(state["model"], state["val_x"], state["tokenizer"], args.batch * 4)
        np.save(args.out_dir / f"val_probs_epoch{epoch}.npy", probs)
        score = micro_f1(state["val_y"], probs)
        history.append({"epoch": epoch, "train_loss": loss, "val_micro_f1_at_0.5": score})
        print(f"epoch {epoch}: train loss {loss:.4f}, val micro-F1@0.5 {score:.4f} (progress only)")
        if score > best_score:
            best_probs, best_epoch, best_score = probs, epoch, score
            if args.save_weights:
                state["model"].save_pretrained(args.out_dir / "weights")
    return best_probs, best_epoch, history


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hashes = data_hashes(args.data_dir)
    revision = resolve_revision(args.model)
    state = build_state(args, revision)
    probs, best_epoch, history = fit(state)
    np.save(args.out_dir / "val_probs.npy", probs)
    run = {
        "model": args.model, "revision": revision, "hyperparameters": vars(args) | {
            "data_dir": str(args.data_dir), "out_dir": str(args.out_dir), "fp16": state["fp16"],
            "max_pos_weight": MAX_POS_WEIGHT, "warmup_ratio": WARMUP_RATIO,
        },
        "seed": args.seed, "epochs": args.epochs, "best_epoch": best_epoch,
        "best_epoch_rule": "max val micro-F1@0.5 (progress signal), first epoch on ties",
        "history": history, "reconstructed": False,
        "torch": version("torch"), "transformers": version("transformers"),
        "data_sha256": hashes,
    }
    write_run(args.out_dir, run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
