"""
=========================================================
Resume Classifier
AI Resume Screening System
=========================================================

Trains and serves the model that predicts a resume's job
category.

Design note (why this looks different from earlier drafts):
the model is fit directly on the string category labels
("Data Science", "Java Developer", ...) rather than on
integer-encoded labels via a separate LabelEncoder. This
means model.predict() already returns the category name —
there is no label_encoder.pkl to lose, forget to load, or
get out of sync with the classifier. scikit-learn classifiers
support string classes natively, so nothing is lost by doing
this — it just removes a whole failure mode.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from config import CLASSIFIER_PATH, RAW_DATA_PATH, VECTORIZER_PATH
from preprocessing import preprocess_text


def build_vectorizer() -> TfidfVectorizer:
    """The single canonical TF-IDF configuration used everywhere."""

    return TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
    )


def build_model(random_state: int = 42) -> LogisticRegression:
    """The single canonical classifier configuration used everywhere."""

    return LogisticRegression(
        max_iter=2000,
        random_state=random_state,
        class_weight="balanced",
    )


def load_dataset(
    csv_path: str | Path = RAW_DATA_PATH,
    text_column: str = "Resume",
    target_column: str = "Category",
) -> pd.DataFrame:
    """Load and lightly validate the training dataset."""

    path = Path(csv_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {path}. "
            f"Expected a CSV with columns '{text_column}' and '{target_column}'."
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Training dataset at {path} is empty.")

    missing = {text_column, target_column} - set(df.columns)
    if missing:
        raise ValueError(
            f"Training dataset is missing expected column(s): {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    return df.dropna(subset=[text_column, target_column])


def train_and_evaluate(
    df: pd.DataFrame,
    text_column: str = "Resume",
    target_column: str = "Category",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train on a held-out split to get honest metrics, then refit the
    final model on 100% of the data (the dataset is small — 962 rows
    across 25 classes — so every example is worth keeping for the
    model that actually ships).

    Returns
    -------
    dict with keys: model, vectorizer, accuracy, macro_f1,
    classification_report (str), classes (list[str]), n_samples.
    """

    cleaned_text = df[text_column].astype(str).apply(preprocess_text)
    labels = df[target_column].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned_text,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    eval_vectorizer = build_vectorizer()
    train_vectors = eval_vectorizer.fit_transform(X_train)
    test_vectors = eval_vectorizer.transform(X_test)

    eval_model = build_model(random_state)
    eval_model.fit(train_vectors, y_train)

    predictions = eval_model.predict(test_vectors)

    accuracy = round(accuracy_score(y_test, predictions) * 100, 2)
    macro_f1 = round(f1_score(y_test, predictions, average="macro") * 100, 2)
    report_text = classification_report(y_test, predictions, zero_division=0)

    # Final model: same configuration, refit on all available data.
    final_vectorizer = build_vectorizer()
    final_vectors = final_vectorizer.fit_transform(cleaned_text)

    final_model = build_model(random_state)
    final_model.fit(final_vectors, labels)

    return {
        "model": final_model,
        "vectorizer": final_vectorizer,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "classification_report": report_text,
        "classes": sorted(labels.unique().tolist()),
        "n_samples": len(df),
    }


def save_artifacts(
    model,
    vectorizer,
    model_path: str | Path = CLASSIFIER_PATH,
    vectorizer_path: str | Path = VECTORIZER_PATH,
) -> None:
    """Save the trained model and vectorizer as plain joblib dumps."""

    model_path = Path(model_path)
    vectorizer_path = Path(vectorizer_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)


def load_artifacts(
    model_path: str | Path = CLASSIFIER_PATH,
    vectorizer_path: str | Path = VECTORIZER_PATH,
):
    """Load the trained model and vectorizer. Raises FileNotFoundError if missing."""

    model_path = Path(model_path)
    vectorizer_path = Path(vectorizer_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Classifier not found at {model_path}. Run train_model.py first."
        )
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Vectorizer not found at {vectorizer_path}. Run train_model.py first."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    return model, vectorizer


def predict_category(cleaned_text: str, model, vectorizer) -> str:
    """
    Predict the job category for already-preprocessed resume text.

    `cleaned_text` must already have gone through
    `preprocessing.preprocess_text` — this function does not
    preprocess again, so the same text isn't cleaned twice.
    """

    vector = vectorizer.transform([cleaned_text])
    prediction = model.predict(vector)[0]

    return str(prediction)


def predict_category_with_confidence(cleaned_text: str, model, vectorizer) -> tuple[str, float]:
    """
    Predict the job category plus the model's confidence (0-100)
    in that prediction, using predict_proba.
    """

    vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(vector)[0]
    probabilities = _safe_predict_proba(model, vector)[0]

    confidence = round(float(probabilities.max()) * 100, 2)

    return str(prediction), confidence


def _safe_predict_proba(model, vector):
    """
    Wraps model.predict_proba() with a clear, actionable error if it
    fails due to a scikit-learn version mismatch between the
    environment that trained/pickled the model and the environment
    now loading it (a real failure mode: internal attributes like
    `multi_class` can be renamed or dropped between scikit-learn
    versions, and pickled model objects aren't reliably portable
    across versions).
    """

    try:
        return model.predict_proba(vector)
    except AttributeError as error:
        raise RuntimeError(
            "predict_proba() failed, most likely because models/classifier.pkl "
            "was trained with a different scikit-learn version than the one "
            "installed here. Pickled scikit-learn models aren't reliably "
            "portable across versions.\n\n"
            "Fix: delete models/classifier.pkl and models/tfidf.pkl, then run "
            "`python train_model.py` again — this retrains and re-saves the "
            "model using your currently installed scikit-learn version.\n\n"
            f"Original error: {error}"
        ) from error


def predict_top_categories(
    cleaned_text: str, model, vectorizer, top_n: int = 5
) -> list[tuple[str, float]]:
    """
    Return the top-N most likely categories with their confidence,
    for the "prediction confidence" chart.
    """

    vector = vectorizer.transform([cleaned_text])
    probabilities = _safe_predict_proba(model, vector)[0]

    ranked = sorted(
        zip(model.classes_, probabilities),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_n]

    return [(str(category), round(float(prob) * 100, 2)) for category, prob in ranked]
