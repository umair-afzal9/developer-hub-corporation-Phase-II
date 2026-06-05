"""
News Topic Classifier — Fine-tuning BERT on AG News Dataset
============================================================
Fine-tunes bert-base-uncased on the AG News dataset (4 classes):
  0: World  |  1: Sports  |  2: Business  |  3: Science/Technology

Usage:
    python train.py                          # full fine-tune
    python train.py --epochs 1 --sample 500  # quick smoke-test
"""

import argparse
import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
import json

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "bert-base-uncased"
NUM_LABELS   = 4
LABEL_NAMES  = ["World", "Sports", "Business", "Sci/Tech"]
OUTPUT_DIR   = "./outputs/bert-ag-news"
MAX_LENGTH   = 128


# ── CLI args ──────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",      type=int,   default=3)
    p.add_argument("--batch_size",  type=int,   default=8)
    p.add_argument("--lr",          type=float, default=2e-5)
    p.add_argument("--max_length",  type=int,   default=MAX_LENGTH)
    p.add_argument("--sample",      type=int,   default=None,
                   help="Use only N samples per split (for quick testing)")
    p.add_argument("--output_dir",  type=str,   default=OUTPUT_DIR)
    return p.parse_args()


# ── Dataset helpers ───────────────────────────────────────────────────────────
def load_and_prepare(sample: int | None, tokenizer, max_length: int):
    """Load AG News and tokenize. Optionally downsample for quick runs."""
    print("📥  Loading AG News dataset …")
    raw = load_dataset("fancyzhx/ag_news")

    if sample:
        raw["train"] = raw["train"].shuffle(seed=42).select(range(sample))
        raw["test"]  = raw["test"].shuffle(seed=42).select(range(sample // 5))

    # AG News labels are 0-indexed; no remapping needed
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding=False,          # DataCollator handles padding
            max_length=max_length,
        )

    print("🔤  Tokenizing …")
    tokenized = raw.map(tokenize, batched=True, remove_columns=["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")
    return tokenized


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc   = accuracy_score(labels, preds)
    f1    = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1_weighted": f1}


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Tokenizer
    print(f"🤖  Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 2. Dataset
    dataset = load_and_prepare(args.sample, tokenizer, args.max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 3. Model
    print(f"🏗   Loading model: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label={i: l for i, l in enumerate(LABEL_NAMES)},
        label2id={l: i for i, l in enumerate(LABEL_NAMES)},
    )

    # 4. Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=500,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # 6. Train
    print("\n🚀  Starting fine-tuning …")
    trainer.train()

    # 7. Final evaluation
    print("\n📊  Final evaluation on test set …")
    results = trainer.evaluate()
    print(f"\n✅  Accuracy  : {results['eval_accuracy']:.4f}")
    print(f"✅  F1 (weighted): {results['eval_f1_weighted']:.4f}")

    # Detailed classification report
    preds_output = trainer.predict(dataset["test"])
    preds  = np.argmax(preds_output.predictions, axis=-1)
    labels = preds_output.label_ids
    report = classification_report(labels, preds, target_names=LABEL_NAMES)
    print("\n📋  Classification Report:\n")
    print(report)

    # Save results
    metrics_path = os.path.join(args.output_dir, "eval_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({**results, "classification_report": report}, f, indent=2)
    print(f"\n💾  Metrics saved → {metrics_path}")

    # 8. Save final model
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"💾  Model saved  → {args.output_dir}")


if __name__ == "__main__":
    main()

