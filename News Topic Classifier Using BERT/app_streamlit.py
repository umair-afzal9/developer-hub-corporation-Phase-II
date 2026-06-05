"""
app_streamlit.py — Streamlit deployment for News Topic Classifier
=================================================================
Run:
    pip install streamlit
    streamlit run app_streamlit.py
"""

import streamlit as st
import plotly.graph_objects as go
from inference import NewsClassifier, LABEL_NAMES, LABEL_EMOJIS, LABEL_COLORS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="News Topic Classifier",
    page_icon="📰",
    layout="centered",
)

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return NewsClassifier("./outputs/bert-ag-news")

clf = load_model()

# ── Examples ──────────────────────────────────────────────────────────────────
EXAMPLES = {
    "🔬 Sci/Tech": "NASA's Artemis mission successfully lands astronauts on the lunar south pole",
    "💼 Business": "S&P 500 hits record high as Fed signals rate cuts ahead",
    "⚽ Sports":   "LeBron James scores 40 points to lead Lakers to playoff victory",
    "🌍 World":    "UN Security Council convenes emergency session over Middle East tensions",
}

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("📰 News Topic Classifier")
st.caption("BERT fine-tuned on AG News · 4 categories: 🌍 World · ⚽ Sports · 💼 Business · 🔬 Sci/Tech")
st.divider()

# Example selector
st.subheader("Try an example")
cols = st.columns(len(EXAMPLES))
for col, (lbl, txt) in zip(cols, EXAMPLES.items()):
    if col.button(lbl, use_container_width=True):
        st.session_state["headline"] = txt

# Text input
headline = st.text_area(
    "Enter a news headline:",
    value=st.session_state.get("headline", ""),
    height=100,
    placeholder="Paste or type any news headline …",
)

if st.button("🔍 Classify", type="primary", use_container_width=True):
    if headline.strip():
        with st.spinner("Running inference …"):
            res = clf.predict(headline)

        label = res["label"]
        conf  = res["confidence"]
        color = res["color"]

        # Result card
        st.markdown(f"""
        <div style="
            background: {color}22;
            border-left: 5px solid {color};
            border-radius: 8px;
            padding: 16px 24px;
            margin: 16px 0;
        ">
            <h2 style="margin:0; color:{color}">{res['emoji']} {label}</h2>
            <p style="margin:4px 0 0; color:#666">Confidence: <strong>{conf*100:.2f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)

        # Horizontal bar chart
        scores = res["all_scores"]
        fig = go.Figure(go.Bar(
            x=list(scores.values()),
            y=[f"{LABEL_EMOJIS[l]} {l}" for l in scores],
            orientation="h",
            marker_color=[LABEL_COLORS[l] for l in scores],
            text=[f"{v*100:.1f}%" for v in scores.values()],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis=dict(range=[0, 1.1], tickformat=".0%", showgrid=False),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=0, r=60, t=20, b=20),
            height=220,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Please enter a headline first.")

st.divider()
st.markdown("""
**Model**: `bert-base-uncased` · **Dataset**: AG News (120K train / 7.6K test)  
**Performance**: ~94% accuracy · ~0.94 weighted F1-score
""")
