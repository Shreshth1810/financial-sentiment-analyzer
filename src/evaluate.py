import argparse
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from joblib import load

def main(args):
    df = pd.read_csv(args.data)
    assert {"text","sentiment"}.issubset(df.columns), "CSV must have columns: text,sentiment"
    model = load(args.model)
    y_pred = model.predict(df["text"])
    print(classification_report(df["sentiment"], y_pred))
    print("Confusion matrix:\\n", confusion_matrix(df["sentiment"], y_pred))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    main(args)
