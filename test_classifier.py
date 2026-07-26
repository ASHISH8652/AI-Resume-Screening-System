"""
=========================================================
Unit Tests — Classifier
AI Resume Screening System
=========================================================

Covers the original label-encoding bug: the classifier used
to be trained on integer-encoded labels via a separate
LabelEncoder that predict_category() never had access to, so
it returned a bare integer instead of a category name like
"Data Science". These tests fail loudly if that regresses.

Requires models/classifier.pkl and models/tfidf.pkl to exist
(run train_model.py first) — tests are skipped otherwise.

Author : Ashish Kumar Prusty
=========================================================
"""

import pytest

from classifier import (
    load_artifacts,
    predict_category,
    predict_category_with_confidence,
    predict_top_categories,
)
from config import CLASSIFIER_PATH, VECTORIZER_PATH
from preprocessing import preprocess_text

pytestmark = pytest.mark.skipif(
    not (CLASSIFIER_PATH.exists() and VECTORIZER_PATH.exists()),
    reason="Trained model not found — run train_model.py first.",
)


@pytest.fixture(scope="module")
def model_and_vectorizer():
    return load_artifacts()


def test_predict_category_returns_a_string_not_an_int(model_and_vectorizer):
    model, vectorizer = model_and_vectorizer

    text = preprocess_text(
        "Experienced Python developer skilled in machine learning, pandas, "
        "numpy, scikit-learn, and deep learning with tensorflow."
    )

    category = predict_category(text, model, vectorizer)

    assert isinstance(category, str)
    assert not category.isdigit()  # this is the exact original bug
    assert len(category) > 0


def test_model_classes_are_strings(model_and_vectorizer):
    model, _ = model_and_vectorizer
    assert model.classes_.dtype == object
    assert all(isinstance(c, str) for c in model.classes_)


def test_predict_with_confidence_returns_valid_range(model_and_vectorizer):
    model, vectorizer = model_and_vectorizer
    text = preprocess_text("Java developer with Spring Boot and Hibernate experience.")

    category, confidence = predict_category_with_confidence(text, model, vectorizer)

    assert isinstance(category, str)
    assert 0 <= confidence <= 100


def test_predict_top_categories_returns_sorted_list(model_and_vectorizer):
    model, vectorizer = model_and_vectorizer
    text = preprocess_text("Data scientist with Python and machine learning experience.")

    top = predict_top_categories(text, model, vectorizer, top_n=5)

    assert len(top) == 5
    probabilities = [prob for _, prob in top]
    assert probabilities == sorted(probabilities, reverse=True)
