#!/usr/bin/env python3
"""
DNABERT-2 (117M) with full fine-tuning: every parameter (transformer backbone +
classification head) is trained on the promoter task, unlike dnabert2_frozen_train.py,
which only fits a logistic-regression head on frozen embeddings.

Hyperparameters are fixed (not swept) per the project proposal; the dev split is used
only for early stopping (on dev loss, matching bilstm_train.py's protocol). The test
set is scored once, with the best-by-dev-loss checkpoint.

Run (from Code/Dan):
    pixi run python dnabert2_finetuned_train.py            # full run
    pixi run python dnabert2_finetuned_train.py --quick    # smoke test on a tiny subset

Output files (results/):
    dnabert2_finetuned_state_dict.pt      best checkpoint (backbone + head), loaded by the app
    dnabert2_finetuned_test_results.json  test metrics, confusion matrix, hyperparameters
    dnabert2_finetuned_training_log.json  per-epoch train/dev loss and dev MCC
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)
from torch import nn
from transformers import get_linear_schedule_with_warmup

from dnabert2_finetuned_model import (DNABERT2_NAME, MAX_LENGTH, get_device,
                                      load_pretrained_dnabert2_for_classification,
                                      tokenize_sequences)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("../data/prom_300_all")
RESULTS_DIR = Path("results")
SEED = 42


def load_split(name: str) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    return df["sequence"].tolist(), df["label"].to_numpy()


def iterate_batches(encodings: dict, labels: np.ndarray, tokenizer, batch_size: int,
                    device: str, shuffle: bool):
    """Yield (input_ids, attention_mask, labels) batches, dynamically padded per batch
    (encodings holds unpadded token-id lists, one per sequence, from tokenize_sequences)."""
    order = np.random.permutation(len(labels)) if shuffle else np.arange(len(labels))
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        batch_ids = [encodings["input_ids"][j] for j in idx]
        padded = tokenizer.pad({"input_ids": batch_ids}, return_tensors="pt")
        yield (padded["input_ids"].to(device), padded["attention_mask"].to(device),
               torch.as_tensor(labels[idx], dtype=torch.long).to(device))


def run_epoch(model, encodings, labels, tokenizer, batch_size, device,
             optimizer=None, scheduler=None, max_grad_norm=1.0):
    """One pass; trains if optimizer is given. Returns (mean loss, promoter probabilities)."""
    training = optimizer is not None
    model.train(training)
    total_loss, probs = 0.0, []
    for input_ids, attention_mask, y in iterate_batches(encodings, labels, tokenizer,
                                                        batch_size, device, shuffle=training):
        with torch.set_grad_enabled(training):
            out = model(input_ids, attention_mask=attention_mask, labels=y)
        if training:
            assert optimizer is not None and scheduler is not None
            optimizer.zero_grad()
            out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
        total_loss += out.loss.item() * len(y)
        probs.append(torch.softmax(out.logits, dim=-1)[:, 1].detach().cpu())
    return total_loss / len(labels), torch.cat(probs).numpy()


def compute_metrics(y_true, probs) -> dict:
    pred = (probs >= 0.5).astype(int)
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=2, help="early stopping on dev loss")
    ap.add_argument("--quick", action="store_true", help="tiny subset smoke test")
    args = ap.parse_args()

    suffix = "_quick" if args.quick else ""
    RESULTS_DIR.mkdir(exist_ok=True)
    ckpt_path = RESULTS_DIR / f"dnabert2_finetuned_state_dict{suffix}.pt"

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    logger.info(f"Device: {device}")

    # ── Load data ───────────────────────────────────────────────────────────
    train_seqs, y_train = load_split("train")
    val_seqs, y_val = load_split("dev")
    test_seqs, y_test = load_split("test")
    if args.quick:
        train_seqs, y_train = train_seqs[:200], y_train[:200]
        val_seqs, y_val = val_seqs[:50], y_val[:50]
        test_seqs, y_test = test_seqs[:50], y_test[:50]
    logger.info(f"Train: {len(y_train):,}  Dev: {len(y_val):,}  Test: {len(y_test):,}")

    # ── Load pretrained DNABERT-2 with a binary classification head ─────────
    logger.info(f"Loading pretrained {DNABERT2_NAME} ...")
    tokenizer, model = load_pretrained_dnabert2_for_classification(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  {n_params:,} trainable parameters")

    train_enc = tokenize_sequences(train_seqs, tokenizer)
    val_enc = tokenize_sequences(val_seqs, tokenizer)
    test_enc = tokenize_sequences(test_seqs, tokenizer)

    # ── Fine-tune ────────────────────────────────────────────────────────────
    steps_per_epoch = (len(y_train) + args.batch - 1) // args.batch
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    logger.info(f"  Epochs {args.epochs}  batch {args.batch}  lr {args.lr}  "
               f"warmup steps {warmup_steps}/{total_steps}")

    history, best_loss, best_epoch, bad = [], float("inf"), 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, _ = run_epoch(model, train_enc, y_train, tokenizer, args.batch, device,
                               optimizer, scheduler, args.max_grad_norm)
        va_loss, va_probs = run_epoch(model, val_enc, y_val, tokenizer, args.batch, device)
        va_mcc = matthews_corrcoef(y_val, (va_probs >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "val_mcc": float(va_mcc)})
        logger.info(f"  epoch {epoch:2d}  train {tr_loss:.4f}  val {va_loss:.4f}  "
                   f"val MCC {va_mcc:.4f}  ({time.time()-t0:.0f}s)")
        if va_loss < best_loss:
            best_loss, best_epoch, bad = va_loss, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                logger.info("  early stopping")
                break
    seconds = time.time() - start

    # ── Reload best-by-dev-loss checkpoint, report dev metrics ──────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device)
    _, va_probs = run_epoch(model, val_enc, y_val, tokenizer, args.batch, device)
    dev_metrics = compute_metrics(y_val, va_probs)
    logger.info(f"Selected epoch {best_epoch}, dev MCC {dev_metrics['mcc']:.4f}")

    # ── Single test-set evaluation ────────────────────────────────────────────
    _, test_probs = run_epoch(model, test_enc, y_test, tokenizer, args.batch, device)
    test_metrics = compute_metrics(y_test, test_probs)
    logger.info("=== Test set ===")
    for k in ("mcc", "accuracy", "f1", "roc_auc"):
        logger.info(f"  {k.upper()}: {test_metrics[k]:.4f}")
    (tn, fp), (fn, tp) = test_metrics["confusion_matrix"]
    logger.info(f"  TN={tn} FP={fp} FN={fn} TP={tp}")

    # ── Save results ──────────────────────────────────────────────────────────
    out = {
        "model": "DNABERT-2 (Full Fine-tuning)",
        "hyperparameters": {
            "pretrained_model": DNABERT2_NAME,
            "epochs": args.epochs,
            "batch_size": args.batch,
            "learning_rate": args.lr,
            "warmup_steps": warmup_steps,
            "max_grad_norm": args.max_grad_norm,
            "early_stopping_patience": args.patience,
            "max_length": MAX_LENGTH,
            "n_params": n_params,
        },
        "best_epoch": best_epoch,
        "dev_mcc": dev_metrics["mcc"],
        "train_seconds": seconds,
        "test_metrics": test_metrics,
    }
    (RESULTS_DIR / f"dnabert2_finetuned_test_results{suffix}.json").write_text(json.dumps(out, indent=2))
    (RESULTS_DIR / f"dnabert2_finetuned_training_log{suffix}.json").write_text(json.dumps(history, indent=2))
    logger.info(f"Saved checkpoint and results to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
