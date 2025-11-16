# src/finbert_finetune_compat.py
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
import numpy as np
import torch
from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
label2id = {l:i for i,l in enumerate(LABELS)}
id2label = {i:l for l,i in label2id.items()}

def encode_batch(batch, tokenizer):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean()
    return {"accuracy": acc}

def main():
    data_path = "data/financial_phrasebank.csv"
    out_dir = "models/finbert_finetuned"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print("Loading CSV:", data_path)
    df = pd.read_csv(data_path)
    df = df[["text","sentiment"]].dropna()
    df = df[df["sentiment"].isin(LABELS)].copy()
    df["label"] = df["sentiment"].map(label2id)

    # train/test split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    print(f"Train rows: {len(train_df)}  Test rows: {len(test_df)}")

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_ds  = Dataset.from_pandas(test_df.reset_index(drop=True))

    print("Loading tokenizer and model (ProsusAI/finbert)...")
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained(
        "ProsusAI/finbert",
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id
    )

    # encode
    train_ds = train_ds.map(lambda x: encode_batch(x, tokenizer), batched=True)
    test_ds  = test_ds.map(lambda x: encode_batch(x, tokenizer), batched=True)

    # training args (compatible)
    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,   # reduce for CPU / low-memory systems
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_dir=f"{out_dir}/logs",
        logging_steps=100,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    print("Starting training...")
    trainer.train()
    print("Saving model to", out_dir)
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print("Done. Fine-tuned model saved at:", out_dir)

if __name__ == "__main__":
    main()
