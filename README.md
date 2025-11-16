# Financial News Sentiment Analyzer (College Edition)

A complete, working college-level project that classifies financial news (positive/neutral/negative) using:
1) **Baseline**: TF-IDF + Logistic Regression
2) **FinBERT** (Hugging Face) for state-of-the-art inference

Includes a Streamlit app, scripts, and a tiny sample dataset.

## Quickstart
```bash
# 0) (Optional) Create virtual env
# python -m venv .venv && source .venv/bin/activate  # (Linux/Mac)
# .venv\Scripts\activate                            # (Windows)

# 1) Install
pip install -r requirements.txt

# 2) (Optional) Replace the dataset
# Put your CSV at data/financial_phrasebank.csv with columns: text,sentiment

# 3) Train the baseline
python src/baseline.py --data data/financial_phrasebank.csv --out models/baseline.joblib
# For a quick demo, you can use data/sample.csv instead of financial_phrasebank.csv

# 4) Evaluate
python src/evaluate.py --data data/financial_phrasebank.csv --model models/baseline.joblib

# 5) Try FinBERT (no training needed)
python src/finbert_infer.py --text "Apple beats earnings; guidance raised."

# 6) Run the UI
streamlit run app/app.py
```

## Dataset schema
```
text,sentiment
"Company beats revenue estimates",positive
"Regulatory probe weighs on shares",negative
"Management expects flat growth",neutral
```
This repo ships **data/sample.csv** so you can run everything without downloads.

## Optional: NewsAPI
Create .env in repo root with:
```
NEWSAPI_KEY=your_key_here
```
Then use the Streamlit app to fetch & score headlines.
