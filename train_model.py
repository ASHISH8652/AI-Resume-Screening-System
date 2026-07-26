"""
=========================================================
Train the Resume Classifier
AI Resume Screening System
=========================================================

Run this from the project root:

    python train_model.py

It loads UpdatedResumeDataSet.csv, trains a TF-IDF
+ Logistic Regression classifier, evaluates it on a held-out
split, then refits on all available data and saves:

    classifier.pkl
    tfidf.pkl
    training_metrics.json

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifier import load_dataset, save_artifacts, train_and_evaluate  # noqa: E402
from config import METRICS_PATH, PROCESSED_DATA_PATH, RAW_DATA_PATH, ensure_directories  # noqa: E402
from preprocessing import preprocess_text  # noqa: E402


def main() -> None:
    ensure_directories()

    print("=" * 70)
    print("AI Resume Screening System — Model Training")
    print("=" * 70)

    print(f"\nLoading dataset from {RAW_DATA_PATH} ...")
    df = load_dataset(RAW_DATA_PATH)
    print(f"Loaded {len(df)} resumes across {df['Category'].nunique()} categories.")

    print("\nPreprocessing text, splitting train/test, training model ...")
    print("(this can take a little while the first run — nltk lemmatization")
    print(" over ~960 resumes is the slow part)\n")

    results = train_and_evaluate(df)

    print("-" * 70)
    print(f"Held-out accuracy : {results['accuracy']}%")
    print(f"Held-out macro F1 : {results['macro_f1']}%")
    print(f"Categories        : {len(results['classes'])}")
    print("-" * 70)
    print("\nPer-category performance (held-out test split):\n")
    print(results["classification_report"])

    save_artifacts(results["model"], results["vectorizer"])

    metrics = {
        "accuracy": results["accuracy"],
        "macro_f1": results["macro_f1"],
        "classes": results["classes"],
        "n_samples": results["n_samples"],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save a copy of the dataset with cleaned text alongside the original —
    # useful for a report/portfolio write-up showing what preprocessing does.
    processed_df = df.copy()
    processed_df["Cleaned_Text"] = processed_df["Resume"].apply(preprocess_text)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"\nSaved model            -> classifier.pkl")
    print(f"Saved vectorizer       -> tfidf.pkl")
    print(f"Saved metrics          -> training_metrics.json")
    print(f"Saved processed data   -> processed_resume_dataset.csv")
    print("\nNote: the final saved model is refit on 100% of the data")
    print("(the accuracy above is measured on a held-out split before that refit).")


if __name__ == "__main__":
    main()
