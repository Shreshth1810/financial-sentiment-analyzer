import argparse
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

DEFAULT_MODEL = "ProsusAI/finbert"

def load_model(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    return tokenizer, model

def predict(texts, tokenizer, model):
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    labels = probs.argmax(axis=1)
    id2label = model.config.id2label if hasattr(model.config, "id2label") else {0:"negative",1:"neutral",2:"positive"}
    mapped = [id2label[int(i)] for i in labels]
    return mapped, probs

def main(args):
    tokenizer, model = load_model(args.model)
    labels, probs = predict([args.text], tokenizer, model)
    print(f"Text: {args.text}")
    print(f"Label: {labels[0]} | probs={probs[0]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    main(args)
