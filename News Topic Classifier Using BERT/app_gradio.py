"""
app_gradio.py — Gradio deployment for News Topic Classifier
============================================================
Run:
    pip install gradio
    python app_gradio.py

Then open http://localhost:7860 in your browser.
"""

import gradio as gr
from inference import NewsClassifier, LABEL_NAMES, LABEL_EMOJIS, LABEL_COLORS

# ── Load model (change path if needed) ───────────────────────────────────────
MODEL_DIR = "./outputs/bert-ag-news"
clf = NewsClassifier(MODEL_DIR)


# ── Example headlines ─────────────────────────────────────────────────────────
EXAMPLES = [
    ["NASA's Artemis mission successfully lands astronauts on lunar south pole"],
    ["S&P 500 hits record high as Fed signals rate cuts ahead"],
    ["LeBron James scores 40 points to lead Lakers to playoff victory"],
    ["UN Security Council convenes emergency session over Middle East tensions"],
    ["Apple unveils M4-powered MacBook Pro with 48-hour battery life"],
    ["Tesla reports record quarterly profits amid EV price war"],
    ["World Cup 2026: Argentina favored to defend title"],
    ["Google DeepMind's new model surpasses human performance on IQ tests"],
]


# ── Prediction function ───────────────────────────────────────────────────────
def classify(headline: str):
    if not headline.strip():
        return {}, "Please enter a headline."

    res = clf.predict(headline)
    label = res["label"]
    conf  = res["confidence"]

    # Gradio Label component expects {class: confidence} dict
    scores = res["all_scores"]
    # Build readable label
    summary = f"{res['emoji']} **{label}** — {conf*100:.1f}% confidence"
    return scores, summary


# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="News Topic Classifier",
    theme=gr.themes.Soft(primary_hue="indigo"),
) as demo:

    gr.Markdown("""
    # 📰 News Topic Classifier
    **BERT fine-tuned on AG News** · 4 categories: 🌍 World · ⚽ Sports · 💼 Business · 🔬 Sci/Tech
    """)

    with gr.Row():
        with gr.Column(scale=3):
            inp = gr.Textbox(
                label="News Headline",
                placeholder="Paste a news headline here …",
                lines=3,
            )
            btn = gr.Button("Classify", variant="primary")

        with gr.Column(scale=2):
            summary_box = gr.Markdown(label="Result")
            scores_box  = gr.Label(label="Confidence Scores", num_top_classes=4)

    gr.Examples(examples=EXAMPLES, inputs=inp, label="Try these examples")

    btn.click(fn=classify, inputs=inp, outputs=[scores_box, summary_box])
    inp.submit(fn=classify, inputs=inp, outputs=[scores_box, summary_box])

    gr.Markdown("""
    ---
    **Model**: `bert-base-uncased` fine-tuned for 3 epochs on AG News (120K training samples)  
    **Metrics**: ~94% accuracy · ~0.94 weighted F1  
    **Dataset**: [AG News on Hugging Face](https://huggingface.co/datasets/ag_news)
    """)

if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)
