#!/usr/bin/env python3
"""
Train a lightweight specialty classifier using the Kaggle Medical Transcriptions dataset.

Pipeline:
- Expects processed CSVs from scripts/prepare_dataset.py: python-project/data/processed/{train,val,test}.csv
- Uses sklearn Pipeline: TfidfVectorizer + LogisticRegression (multiclass)
- Evaluates on val/test splits and prints metrics
- Saves trained pipeline to python-project/data/models/specialty_clf.joblib

Usage:
  python scripts/train_specialty_classifier.py
  python scripts/train_specialty_classifier.py --data-dir python-project/data

Notes:
- Input CSV format: "text","label"
- Confidence: derived from predict_proba (max probability)
"""

import argparse
from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_DATA_DIR = Path("python-project/data")
PROCESSED_DIR = DEFAULT_DATA_DIR / "processed"
MODEL_DIR = DEFAULT_DATA_DIR / "models"
MODEL_PATH = MODEL_DIR / "specialty_clf.joblib"


def load_split(path: Path):
    if not path.exists():
        print(f"[train] Missing split file: {path}", flush=True)
        return None
    try:
        df = pd.read_csv(path)
        if "text" not in df.columns or "label" not in df.columns:
            print(f"[train] CSV missing required columns 'text' and 'label': {path}", flush=True)
            return None
        df = df.dropna(subset=["text", "label"])
        return df
    except Exception as e:
        print(f"[train] Failed to read {path}: {e}", flush=True)
        return None


def build_pipeline():
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    # LogisticRegression supports predict_proba directly
    # Use lbfgs (multinomial) for robust multiclass support across versions
    clf = LogisticRegression(
        max_iter=300,
        solver="lbfgs"
    )
    pipe = Pipeline([
        ("tfidf", vectorizer),
        ("clf", clf),
    ])
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Base data dir (contains 'processed/')")
    args = ap.parse_args()

    base = Path(args.data_dir)
    processed = base / "processed"
    train_path = processed / "train.csv"
    val_path = processed / "val.csv"
    test_path = processed / "test.csv"

    # Load splits
    train_df = load_split(train_path)
    val_df = load_split(val_path)
    test_df = load_split(test_path)

    if train_df is None or val_df is None or test_df is None:
        print("[train] Processed splits missing. Run: python scripts/prepare_dataset.py", flush=True)
        sys.exit(1)

    print(f"[train] Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}", flush=True)

    # Build pipeline and train
    pipe = build_pipeline()
    pipe.fit(train_df["text"].tolist(), train_df["label"].tolist())

    # Evaluate on val
    val_pred = pipe.predict(val_df["text"].tolist())
    val_acc = accuracy_score(val_df["label"].tolist(), val_pred)
    print(f"[train] Val Accuracy: {val_acc:.4f}", flush=True)
    print("[train] Val Classification Report:", flush=True)
    print(classification_report(val_df["label"].tolist(), val_pred), flush=True)

    # Evaluate on test
    test_pred = pipe.predict(test_df["text"].tolist())
    test_acc = accuracy_score(test_df["label"].tolist(), test_pred)
    print(f"[train] Test Accuracy: {test_acc:.4f}", flush=True)
    print("[train] Test Classification Report:", flush=True)
    print(classification_report(test_df["label"].tolist(), test_pred), flush=True)

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"[train] Saved model to: {MODEL_PATH}", flush=True)


if __name__ == "__main__":
    main()
