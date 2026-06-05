"""
inference.py — Load fine-tuned model and run predictions
=========================================================
Can be used standalone or imported by the Gradio/Streamlit app.

    from inference import NewsClassifier
    clf = NewsClassifier("./outputs/bert-ag-news")
    result = clf.predict("Apple unveils new M4 MacBook Pro lineup")
    # → {"label": "Sci/Tech", "confidence": 0.97, "all_scores": {...}}
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_EMOJIS = {
    "World":    "🌍",
    "Sports":   "⚽",
    "Business": "💼",
    "Sci/Tech": "🔬",
}
LABEL_COLORS = {
    "World":    "#3B82F6",
    "Sports":   "#10B981",
    "Business": "#F59E0B",
    "Sci/Tech": "#8B5CF6",
}


class NewsClassifier:
    """Wraps a fine-tuned BERT model for single or batch inference."""

    def __init__(self, model_dir: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading model from '{model_dir}' on {self.device} …")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str, top_k: int = 4) -> dict:
        """Return label, confidence, and full score distribution."""
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy()

        top_idx   = int(probs.argmax())
        label     = LABEL_NAMES[top_idx]
        confidence = float(probs[top_idx])

        all_scores = {LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))}

        return {
            "label":      label,
            "emoji":      LABEL_EMOJIS[label],
            "color":      LABEL_COLORS[label],
            "confidence": confidence,
            "all_scores": all_scores,
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Batch inference for efficiency."""
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()

        results = []
        for row in probs:
            idx   = int(row.argmax())
            label = LABEL_NAMES[idx]
            results.append({
                "label":      label,
                "emoji":      LABEL_EMOJIS[label],
                "color":      LABEL_COLORS[label],
                "confidence": float(row[idx]),
                "all_scores": {LABEL_NAMES[i]: float(row[i]) for i in range(4)},
            })
        return results
