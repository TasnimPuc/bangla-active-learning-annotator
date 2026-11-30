"""Smart Annotation Tool: upload Bangla texts, define labels, and label what the model asks for next.

    streamlit run app/streamlit_app.py
Progress is saved to ./annotations/<file>.json after every click, so a reload continues where you stopped.
"""
import hashlib
import os
import sys
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import streamlit as st

from src.al import Session
from src.data import normalizer

EMBEDDER = os.environ.get("EMBEDDER", "intfloat/multilingual-e5-base")
SAVE = Path(os.environ.get("ANNOTATION_DIR", "annotations"))
st.set_page_config(page_title="Smart Annotation Tool", page_icon="🏷️", layout="wide")


@st.cache_resource
def encoder():
    from src.embed import Encoder
    return Encoder(EMBEDDER, 32)


@st.cache_data(show_spinner="টেক্সট এমবেড হচ্ছে…")
def embeddings(texts: tuple):
    return encoder()(list(texts))


st.title("🏷️ Smart Annotation Tool — বাংলা টেক্সট লেবেলিং")
st.caption("মডেল নিজেই বলে দেয় কোন টেক্সট আগে লেবেল করলে সবচেয়ে বেশি লাভ (active learning, modAL)।")
with st.sidebar:
    up = st.file_uploader("CSV বা TXT (প্রতি লাইনে একটি টেক্সট)", type=["csv", "txt"])
    labels_txt = st.text_input("লেবেল (কমা দিয়ে)", "neutral, positive, negative")
    strat = st.selectbox("কোন নিয়মে পরের টেক্সট বাছবে", ["margin", "least_confidence", "entropy", "ranked_batch", "random"])
    k = st.slider("একসাথে কয়টি দেখাবে", 1, 10, 5)
    thr = st.slider("অটো-লেবেলের নিশ্চয়তা", 0.80, 0.99, 0.95)
if up is None:
    st.info("বাম পাশে একটি ফাইল দিন।")
    st.stop()
raw = up.getvalue()
if up.name.lower().endswith(".csv"):
    df = pd.read_csv(up)
    col = st.sidebar.selectbox("টেক্সট কলাম", list(df.columns))
    texts = df[col].dropna().astype(str).tolist()
else:
    texts = [l.strip() for l in raw.decode("utf-8", "ignore").splitlines() if l.strip()]
norm = normalizer(True)
texts = [norm(t) for t in texts]
labels = [l.strip() for l in labels_txt.split(",") if l.strip()]
key = hashlib.sha1(raw + labels_txt.encode()).hexdigest()[:10]
sess_key = f"s_{key}_{strat}"
if sess_key not in st.session_state:
    st.session_state[sess_key] = Session(texts, embeddings(tuple(texts)), labels, SAVE / f"{Path(up.name).stem}_{key}.json", strat)
S: Session = st.session_state[sess_key]

n_lab = len(S.given)
c1, c2, c3 = st.columns(3)
c1.metric("লেবেল করা", f"{n_lab} / {len(texts)}")
c2.metric("বাকি", len(S.pool()))
if S.clf is not None and n_lab >= 10:
    from sklearn.model_selection import cross_val_score
    idx = list(S.given)
    yy = np.array([S.given[i] for i in idx])
    folds = int(min(5, np.bincount(yy).min())) if len(set(yy)) > 1 else 0
    if folds >= 2:
        from src.al import estimator
        c3.metric("আনুমানিক accuracy (CV)", f"{cross_val_score(estimator(), S.X[idx], yy, cv=folds).mean():.0%}")

for i in S.next_batch(k):
    with st.container(border=True):
        st.markdown(f"**{S.texts[i]}**")
        pred, conf = S.predict(i)
        if pred is not None:
            st.caption(f"মডেলের অনুমান: {labels[pred]} ({conf:.0%})")
        cols = st.columns(len(labels) + 1)
        for j, lab in enumerate(labels):
            if cols[j].button(lab, key=f"{sess_key}_{i}_{j}"):
                S.label(i, j)
                st.rerun()
        if cols[-1].button("বাদ দিন", key=f"{sess_key}_{i}_skip"):
            S.skip(i)
            st.rerun()

st.divider()
auto = S.auto_label(thr)
st.write(f"মডেল {len(auto)}টি টেক্সটে ≥{thr:.0%} নিশ্চিত।")
inc = st.checkbox("ডাউনলোডে মডেলের অটো-লেবেলও রাখুন")
st.download_button("লেবেল করা CSV ডাউনলোড", S.export(inc, thr).to_csv(index=False).encode("utf-8-sig"),
                   f"{Path(up.name).stem}_labels.csv", "text/csv")
