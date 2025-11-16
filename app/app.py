# app/app.py
import streamlit as st
import pandas as pd
from joblib import load
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Financial News Sentiment", page_icon="📈", layout="centered")
st.title("📈 Financial News Sentiment — Baseline + FinBERT (LLM)")

# ---------- Helpers ----------
@st.cache_resource
def load_baseline_model(path="models/baseline_real.joblib"):
    try:
        return load(path)
    except Exception:
        return None

@st.cache_resource
def load_transformer_model(model_name_or_path="ProsusAI/finbert"):
    """
    Returns (tokenizer, model). Accepts either an HF id (e.g. 'ProsusAI/finbert')
    or a local path (e.g. 'models/finbert_finetuned').
    """
    tok = AutoTokenizer.from_pretrained(model_name_or_path)
    mod = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
    # put model on cpu or cuda if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod.to(device)
    return tok, mod, device

def finbert_predict(texts, tokenizer, model, device):
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=256)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        outputs = model(**enc)
        logits = outputs.logits.cpu().numpy()
    probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    labels_idx = logits.argmax(axis=1)
    # try to read labels from model config
    id2label = getattr(model.config, "id2label", None)
    if id2label is None:
        id2label = {0: "negative", 1: "neutral", 2: "positive"}
    labels = [id2label[int(i)] for i in labels_idx]
    return labels, probs

# ---------- UI ----------
st.sidebar.header("Model & Dataset")
model_choice = st.sidebar.selectbox("Select model", options=[
    "Baseline (TF-IDF + LogisticRegression)",
    "FinBERT (ProsusAI/finbert) — pretrained",
    "FinBERT (local path: models/finbert_finetuned) — fine-tuned (if available)"
])
st.sidebar.markdown("**Dataset:**** `data/financial_phrasebank.csv` (replace with `financial_phrasebank_real.csv` if using real dataset)")

tab1, tab2 = st.tabs(["Single Text", "Batch CSV"])

# Preload baseline (fast)
baseline_model = load_baseline_model("models/baseline_real.joblib") or load_baseline_model("models/baseline.joblib")

with tab1:
    st.subheader("Single headline / sentence")
    text = st.text_area("Enter headline or short paragraph", height=120)
    if st.button("Analyze", use_container_width=True):
        if not text or text.strip() == "":
            st.error("Please enter text to analyze.")
        else:
            if model_choice.startswith("Baseline"):
                if baseline_model is None:
                    st.error("Baseline model not found. Train it first (models/baseline_real.joblib).")
                else:
                    pred = baseline_model.predict([text])[0]
                    st.success(f"Baseline prediction: **{pred}**")
            else:
                # determine model id/path
                if "local path" in model_choice:
                    model_path = "models/finbert_finetuned"
                else:
                    model_path = "ProsusAI/finbert"
                with st.spinner("Loading FinBERT (may download model on first run)..."):
                    try:
                        tok, mod, device = load_transformer_model(model_path)
                    except Exception as e:
                        st.error(f"Error loading model `{model_path}`: {e}")
                        raise
                labels, probs = finbert_predict([text], tok, mod, device)
                st.success(f"FinBERT prediction: **{labels[0]}**")
                st.write("Probabilities:", probs[0].tolist())

with tab2:
    st.subheader("Batch predict from CSV")
    up = st.file_uploader("Upload CSV with a `text` column", type=["csv"])
    engine = st.selectbox("Engine for batch", ["Baseline (fast)", "FinBERT (pretrained)", "FinBERT (local fine-tuned)"])
    if up and st.button("Run Batch", use_container_width=True):
        df = pd.read_csv(up)
        if "text" not in df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            if engine.startswith("Baseline"):
                if baseline_model is None:
                    st.error("Train baseline first (models/baseline_real.joblib).")
                else:
                    df["pred"] = baseline_model.predict(df["text"].fillna("").astype(str).tolist())
            else:
                model_path = "models/finbert_finetuned" if "fine-tuned" in engine else "ProsusAI/finbert"
                with st.spinner("Loading FinBERT (may download model on first run)..."):
                    tok, mod, device = load_transformer_model(model_path)
                labels, probs = finbert_predict(df["text"].fillna("").astype(str).tolist(), tok, mod, device)
                df["pred"] = labels
                # add probs as columns for inspection
                prob_cols = []
                for i in range(probs.shape[1]):
                    colname = f"prob_{i}"
                    df[colname] = [float(x) for x in probs[:, i]]
                    prob_cols.append(colname)
            st.dataframe(df.head(50))
            st.download_button("Download results", df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")

st.caption("Tip: First FinBERT run will download the model weights. If it stalls, try again or use a different network.")
