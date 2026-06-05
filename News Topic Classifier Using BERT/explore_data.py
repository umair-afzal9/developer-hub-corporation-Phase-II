"""
explore_data.py — Dataset exploration for AG News
==================================================
Run this FIRST to understand the dataset before training.

    python explore_data.py
"""

from datasets import load_dataset
import collections

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def main():
    print("=" * 60)
    print("  AG News Dataset Explorer")
    print("=" * 60)

    print("\n📥  Loading AG News dataset...")
    ds = load_dataset("fancyzhx/ag_news")
    print(f"\n  Dataset loaded:\n{ds}")

    # ── Class distribution ────────────────────────────────────────
    print("\n  Class distribution (train split):")
    counts = collections.Counter(ds["train"]["label"])
    total = sum(counts.values())
    for idx, name in enumerate(LABEL_NAMES):
        n = counts[idx]
        bar = "█" * (n // 1500)
        print(f"  {name:10s}  {bar}  {n:,} ({n/total*100:.1f}%)")

    print("\n  Class distribution (test split):")
    counts_test = collections.Counter(ds["test"]["label"])
    total_test = sum(counts_test.values())
    for idx, name in enumerate(LABEL_NAMES):
        n = counts_test[idx]
        print(f"  {name:10s}  {n:,} ({n/total_test*100:.1f}%)")

    # ── Sample headlines ──────────────────────────────────────────
    print("\n  Sample headlines per class:\n")
    seen = set()
    for item in ds["train"]:
        label = item["label"]
        if label not in seen:
            seen.add(label)
            print(f"  [{LABEL_NAMES[label]}]")
            print(f"  {item['text'][:120]}\n")
        if len(seen) == 4:
            break

    # ── Sequence length stats ─────────────────────────────────────
    print("📏  Text length stats (characters):")
    lengths = [len(x["text"]) for x in ds["train"]]
    print(f"  Min    : {min(lengths)}")
    print(f"  Max    : {max(lengths)}")
    print(f"  Mean   : {sum(lengths)//len(lengths)}")
    print(f"  Median : {sorted(lengths)[len(lengths)//2]}")

    print("\n  Exploration complete. Run train.py next.\n")


if __name__ == "__main__":
    main()