# src/get_financial_phrasebank.py
from datasets import load_dataset
import pandas as pd
import os

def main():
    # load the version where all annotators agree (clean)
    ds = load_dataset("financial_phrasebank", "sentences_allagree")
    df = ds["train"].to_pandas()
    # the dataset fields might be ['sentence', 'label'] where label is 0/1/2 mapping
    # Let's inspect and adapt:
    if "sentence" in df.columns and "label" in df.columns:
        df = df.rename(columns={"sentence": "text"})
        # Map labels: dataset uses 0=negative,1=neutral,2=positive (confirm by printing if unsure)
        id2label = {0: "negative", 1: "neutral", 2: "positive"}
        df["sentiment"] = df["label"].map(id2label)
        df = df[["text", "sentiment"]]
    elif "text" in df.columns and "sentiment" in df.columns:
        pass
    else:
        # fallback: try common fields
        df.columns = [c.lower() for c in df.columns]
        if "sentence" in df.columns:
            df = df.rename(columns={"sentence":"text"})
        if "label" in df.columns:
            id2label = {0: "negative", 1: "neutral", 2: "positive"}
            df["sentiment"] = df["label"].map(id2label)
            df = df[["text","sentiment"]]

    out_dir = "data"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "financial_phrasebank_real.csv")
    df.to_csv(out_path, index=False)
    print("Saved:", out_path)
    print("Rows:", len(df))
    print("Label counts:\n", df['sentiment'].value_counts())

if __name__ == "__main__":
    main()
