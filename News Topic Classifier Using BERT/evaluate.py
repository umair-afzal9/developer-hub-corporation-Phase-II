"""
evaluate.py — Evaluate the fine-tuned BERT model on AG News test set
=====================================================================
Run AFTER train.py has saved a model to ./outputs/bert-ag-news

    python evaluate.py
    python evaluate.py --model_dir ./outputs/bert-ag-news
"""

import argparse
import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", type=str, default="./outputs/bert-ag-news")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.model_dir):
        print(f"  Model not found at '{args.model_dir}'")
        print("    Run train.py first to fine-tune the model.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {device}")

    # Load model & tokenizer
    print(f"\n  Loading model from {args.model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    # Load test data
    print("  Loading AG News test split ...")
    ds = load_dataset("fancyzhx/ag_news", split="test")

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding=False,
            max_length=args.max_length,
        )

    tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    collator = DataCollatorWithPadding(tokenizer)
    loader = DataLoader(tokenized, batch_size=args.batch_size, collate_fn=collator)

    # Run inference
    print(f"\n  Running inference on {len(ds):,} test samples ...")
    all_preds, all_labels = [], []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            labels = batch["labels"].cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
            if (i + 1) % 10 == 0:
                print(f"  Batch {i+1}/{len(loader)} ...")

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Metrics ───────────────────────────────────────────────────
    acc = accuracy_score(all_labels, all_preds)
    f1_w = f1_score(all_labels, all_preds, average="weighted")
    f1_m = f1_score(all_labels, all_preds, average="macro")

    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy         : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1 (weighted)    : {f1_w:.4f}")
    print(f"  F1 (macro)       : {f1_m:.4f}")

    print("\n  Per-class report:\n")
    print(classification_report(all_labels, all_preds, target_names=LABEL_NAMES))

    # ── Confusion matrix (text) ───────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    print("  Confusion matrix (rows=true, cols=predicted):\n")
    header = f"{'':12s}" + "".join(f"{n:>12s}" for n in LABEL_NAMES)
    print(header)
    print("-" * (12 + 12 * 4))
    for i, row in enumerate(cm):
        row_str = f"{LABEL_NAMES[i]:12s}" + "".join(f"{v:>12d}" for v in row)
        print(row_str)

    print("\n  Evaluation complete.\n")


if __name__ == "__main__":
    main()
