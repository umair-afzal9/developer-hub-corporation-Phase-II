"""
predict.py — Run predictions on custom headlines from the terminal
==================================================================
Run AFTER train.py has saved a model to ./outputs/bert-ag-news

    # Single headline
    python predict.py --text "Apple unveils new M4 MacBook Pro"

    # Interactive mode (keep typing headlines)
    python predict.py --interactive

    # Batch from a text file (one headline per line)
    python predict.py --file headlines.txt
"""

import argparse
import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABEL_NAMES  = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_ICONS  = ["🌍", "⚽", "💼", "🔬"]
LABEL_COLORS = ["\033[34m", "\033[32m", "\033[33m", "\033[35m"]  # blue/green/yellow/magenta
RESET        = "\033[0m"
BOLD         = "\033[1m"


def parse_args():
    p = argparse.ArgumentParser(description="Classify news headlines with fine-tuned BERT.")
    p.add_argument("--model_dir",   type=str, default="./outputs/bert-ag-news")
    p.add_argument("--max_length",  type=int, default=128)
    p.add_argument("--text",        type=str, default=None, help="Single headline to classify")
    p.add_argument("--file",        type=str, default=None, help="Text file with one headline per line")
    p.add_argument("--interactive", action="store_true",    help="Interactive REPL mode")
    return p.parse_args()


def load_model(model_dir, device):
    print(f"📦  Loading model from '{model_dir}' ...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    print(f"✅  Model ready on {device}\n")
    return tokenizer, model


def predict(text, tokenizer, model, device, max_length=128):
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy()
    top = int(probs.argmax())
    return top, probs


def print_result(text, top, probs):
    lbl   = LABEL_NAMES[top]
    icon  = LABEL_ICONS[top]
    color = LABEL_COLORS[top]
    conf  = probs[top]

    print(f"\n  Headline : {text}")
    print(f"  {BOLD}Predicted: {color}{icon} {lbl}{RESET}  ({conf*100:.1f}% confidence)")
    print()

    for i in range(4):
        bar_len = int(probs[i] * 30)
        bar     = "█" * bar_len + "░" * (30 - bar_len)
        marker  = " ◀" if i == top else ""
        print(f"  {LABEL_NAMES[i]:10s}  {LABEL_COLORS[i]}{bar}{RESET}  {probs[i]*100:5.1f}%{marker}")
    print()


def main():
    args = parse_args()

    if not os.path.exists(args.model_dir):
        print(f"❌  Model not found at '{args.model_dir}'")
        print("    Run train.py first.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_model(args.model_dir, device)

    # ── Single headline ───────────────────────────────────────────
    if args.text:
        top, probs = predict(args.text, tokenizer, model, device, args.max_length)
        print_result(args.text, top, probs)

    # ── Batch from file ───────────────────────────────────────────
    elif args.file:
        if not os.path.exists(args.file):
            print(f"❌  File not found: {args.file}")
            return
        with open(args.file) as f:
            lines = [l.strip() for l in f if l.strip()]
        print(f"📄  Classifying {len(lines)} headlines from '{args.file}'\n")
        for line in lines:
            top, probs = predict(line, tokenizer, model, device, args.max_length)
            print_result(line, top, probs)

    # ── Interactive mode ──────────────────────────────────────────
    elif args.interactive:
        print("💬  Interactive mode — type a headline and press Enter.")
        print("    Type 'exit' or press Ctrl+C to quit.\n")
        while True:
            try:
                text = input("  Headline: ").strip()
                if not text:
                    continue
                if text.lower() in ("exit", "quit", "q"):
                    break
                top, probs = predict(text, tokenizer, model, device, args.max_length)
                print_result(text, top, probs)
            except KeyboardInterrupt:
                print("\n  Bye!")
                break

    else:
        print("Usage:")
        print("  python predict.py --text 'Your headline here'")
        print("  python predict.py --interactive")
        print("  python predict.py --file headlines.txt")


if __name__ == "__main__":
    main()
