# 📰 News Topic Classifier — BERT Fine-tuning on AG News

Fine-tune `bert-base-uncased` to classify news headlines into **4 categories**.
Everything runs as plain `.py` scripts — no Jupyter needed.

---

## 🗂 Project Structure

```
news_classifier/
├── src/
│   ├── explore_data.py    # Step 1 — understand the dataset
│   ├── train.py           # Step 2 — fine-tune BERT
│   ├── evaluate.py        # Step 3 — accuracy + F1 report
│   ├── predict.py         # Step 4 — run predictions (CLI / interactive)
│   ├── inference.py       # Reusable classifier class (used by apps)
│   ├── app_gradio.py      # Web app (Gradio)
│   └── app_streamlit.py   # Web app (Streamlit)
├── outputs/               # Saved model written here after training
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start (VS Code Terminal)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Explore the dataset
```bash
python src/explore_data.py
```

### 3. Fine-tune BERT
```bash
# Full training (~94% accuracy)
python src/train.py

# Quick smoke-test (500 samples, 1 epoch)
python src/train.py --epochs 1 --sample 500
```

### 4. Evaluate the model
```bash
python src/evaluate.py
```

### 5. Predict on your own headlines
```bash
# Single headline
python src/predict.py --text "Apple unveils new M4 MacBook Pro"

# Interactive REPL — keep typing headlines
python src/predict.py --interactive

# Batch from file (one headline per line)
python src/predict.py --file headlines.txt
```

### 6. Launch the web app
```bash
# Gradio
python src/app_gradio.py

# Streamlit
streamlit run app_streamlit.py
```

---

## 📊 Expected Results

| Metric | Score |
|--------|-------|
| Accuracy | ~94% |
| Weighted F1 | ~0.94 |

| Class | F1 |
|-------|----|
| World | ~0.93 |
| Sports | ~0.98 |
| Business | ~0.91 |
| Sci/Tech | ~0.93 |
