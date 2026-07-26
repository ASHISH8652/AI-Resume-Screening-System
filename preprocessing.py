"""
=========================================================
Text Preprocessing
AI Resume Screening System
=========================================================

Cleans raw resume / job description text into a normalized
form suitable for TF-IDF vectorization: lowercase, no HTML,
no URLs/emails/phone numbers, no punctuation or digits, no
stopwords, lemmatized.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import re
import string

import contractions
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def _ensure_nltk_data() -> None:
    """
    Download the NLTK corpora this module needs, if they aren't
    already present. Needed because Streamlit Cloud (and any fresh
    environment) clones the repo and runs `streamlit run app.py`
    directly — there's no separate "run train_model.py once first"
    step to have triggered this download already.
    """

    required = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }

    for path, package in required.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


_ensure_nltk_data()

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

_URL_RE = re.compile(r"http\S+|www\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_PHONE_RE = re.compile(r"\+?\d[\d\-\(\)\s]{8,}\d")
_DIGIT_RE = re.compile(r"\d+")
_WHITESPACE_RE = re.compile(r"\s+")

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(text) -> str:
    """
    Lowercase, expand contractions, strip HTML/URLs/emails/
    phone numbers/digits/punctuation, and collapse whitespace.

    Accepts any input; non-string input is safely converted.
    """

    if text is None:
        return ""

    text = str(text)

    if not text.strip():
        return ""

    text = text.lower()

    try:
        text = contractions.fix(text)
    except Exception:
        # contractions.fix can choke on unusual unicode; skip rather than crash
        pass

    text = BeautifulSoup(text, "html.parser").get_text()

    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    text = _DIGIT_RE.sub(" ", text)

    text = text.translate(_PUNCT_TABLE)

    text = _WHITESPACE_RE.sub(" ", text)

    return text.strip()


def remove_stopwords(text: str) -> str:
    """Remove English stopwords from already-cleaned text."""

    if not text:
        return ""

    words = [word for word in text.split() if word not in STOP_WORDS]

    return " ".join(words)


def lemmatize(text: str) -> str:
    """Lemmatize each word in already-cleaned text."""

    if not text:
        return ""

    words = [LEMMATIZER.lemmatize(word) for word in text.split()]

    return " ".join(words)


def preprocess_text(text) -> str:
    """
    Full NLP preprocessing pipeline: clean -> remove stopwords -> lemmatize.

    This is idempotent-safe: running it twice on already-processed
    text does not change the result further (no punctuation/stopwords
    remain to remove, and lemmatizing a lemma is a no-op).
    """

    text = clean_text(text)
    text = remove_stopwords(text)
    text = lemmatize(text)

    return text
