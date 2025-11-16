import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump
import nltk

def load_data(path):
    df = pd.read_csv(path)
    assert {"text","sentiment"}.issubset(df.columns), "CSV must have columns: text,sentiment"
    return df

def main(args):
    nltk.download("stopwords", quiet=True)
    df = load_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["sentiment"], test_size=0.2, random_state=42
)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=200))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:\\n", confusion_matrix(y_test, y_pred))
    dump(pipe, args.out)
    print(f"Saved model to {args.out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to CSV with columns text,sentiment")
    parser.add_argument("--out", default="models/baseline.joblib")
    args = parser.parse_args()
    main(args)
