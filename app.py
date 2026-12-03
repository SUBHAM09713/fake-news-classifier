"""Streamlit app: paste a news article, get fake/real prediction and the words behind it.

Run:  streamlit run app.py   (trains the model on first start if it is missing)
"""

from pathlib import Path

import joblib
import streamlit as st

from src.clean import clean
from src.model import explain, real_probability

MODEL = Path(__file__).parent / "models" / "model_clean.joblib"

st.set_page_config(page_title="Fake News Classifier", page_icon="📰")
st.title("📰 Fake News Classifier")
st.caption("TF-IDF + linear model trained on ~45k news articles. "
           "Source clues like '(Reuters)' were removed, so it judges the writing, not the outlet.")

@st.cache_resource(show_spinner="First start: downloading 45k articles and training (2-3 minutes)…")
def load_model():
    # On a fresh deployment (e.g. Streamlit Cloud) there is no saved model yet:
    # train the best model from the comparison once and reuse it.
    if not MODEL.exists():
        from src.train import train_app_model
        return train_app_model()
    return joblib.load(MODEL)


pipe = load_model()
title = st.text_input("Headline")
body = st.text_area("Article text", height=220)

if st.button("Check", type="primary"):
    text = clean(f"{title}. {body}")
    if len(text.split()) < 15:
        st.warning("Paste a bit more text (at least a few sentences) for a useful prediction.")
        st.stop()

    p_real = float(real_probability(pipe, [text])[0])
    if p_real >= 0.5:
        st.success(f"Looks **REAL** (confidence {p_real:.0%})")
    else:
        st.error(f"Looks **FAKE** (confidence {1 - p_real:.0%})")

    fake_words, real_words = explain(pipe, text)
    c1, c2 = st.columns(2)
    c1.markdown("**Words pointing to fake**")
    c1.write(", ".join(w for w, _ in fake_words) or "–")
    c2.markdown("**Words pointing to real**")
    c2.write(", ".join(w for w, _ in real_words) or "–")

    st.caption("This model learns writing style from 2016–2017 US political news. "
               "It can't check facts, so treat the result as a hint, not proof.")
