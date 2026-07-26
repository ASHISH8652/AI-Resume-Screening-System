"""
=========================================================
Unit Tests
Text Preprocessing
AI Resume Screening System
=========================================================

Author : Ashish Kumar Prusty
"""

import pytest  # type: ignore

from preprocessing import (
    clean_text,
    remove_stopwords,
    lemmatize,
    preprocess_text,
)


# ==========================================================
# CLEAN TEXT
# ==========================================================

def test_clean_text_lowercase():

    text = "HELLO WORLD"

    result = clean_text(text)

    assert result == "hello world"


def test_clean_text_remove_punctuation():

    text = "Python, Java!"

    result = clean_text(text)

    assert "," not in result
    assert "!" not in result


def test_clean_text_remove_numbers():

    text = "Python 123 Java 456"

    result = clean_text(text)

    assert "123" not in result
    assert "456" not in result


def test_clean_text_remove_email():

    text = "Contact me at test@gmail.com"

    result = clean_text(text)

    assert "gmail" not in result
    assert "@" not in result


def test_clean_text_remove_url():

    text = "Visit https://example.com"

    result = clean_text(text)

    assert "http" not in result


# ==========================================================
# STOPWORDS
# ==========================================================

def test_remove_stopwords():

    text = "this is a machine learning project"

    result = remove_stopwords(text)

    # Check whole words, not substrings — "machine" and "learning"
    # both legitimately contain the letter "a".
    words = result.split()

    assert "this" not in words
    assert "is" not in words
    assert "a" not in words
    assert result == "machine learning project"


# ==========================================================
# LEMMATIZATION
# ==========================================================

def test_lemmatize_plural():

    text = "cars"

    result = lemmatize(text)

    assert result == "car"


def test_lemmatize_multiple():

    text = "cars students books"

    result = lemmatize(text)

    assert "car" in result
    assert "student" in result
    assert "book" in result


# ==========================================================
# COMPLETE PREPROCESSING
# ==========================================================

def test_preprocess_pipeline():

    text = """
    Hello!!
    My email is abc@gmail.com.
    Visit https://google.com
    Python Developer 2025
    """

    result = preprocess_text(text)

    assert "@" not in result
    assert "http" not in result
    assert "2025" not in result


def test_preprocess_returns_string():

    result = preprocess_text("Python Developer")

    assert isinstance(result, str)


def test_preprocess_not_empty():

    result = preprocess_text("Machine Learning Engineer")

    assert len(result) > 0


# ==========================================================
# EDGE CASES
# ==========================================================

def test_empty_string():

    result = preprocess_text("")

    assert result == ""


def test_spaces_only():

    result = preprocess_text("     ")

    assert result == ""


def test_none_input():

    result = preprocess_text(None)

    assert isinstance(result, str)


def test_numeric_input():

    result = preprocess_text(12345)

    assert isinstance(result, str)


# ==========================================================
# HTML
# ==========================================================

def test_remove_html():

    text = "<h1>Hello</h1><p>World</p>"

    result = preprocess_text(text)

    assert "<h1>" not in result
    assert "</p>" not in result


# ==========================================================
# PHONE NUMBER
# ==========================================================

def test_remove_phone():

    text = "Call me 9876543210"

    result = preprocess_text(text)

    assert "9876543210" not in result


# ==========================================================
# SPECIAL CHARACTERS
# ==========================================================

def test_special_characters():

    text = "@#$%^&*() Python!!!"

    result = preprocess_text(text)

    assert "@" not in result
    assert "#" not in result
    assert "python" in result


# ==========================================================
# CONSISTENCY
# ==========================================================

def test_repeatability():

    text = "Machine Learning Engineer"

    first = preprocess_text(text)
    second = preprocess_text(text)

    assert first == second


# ==========================================================
# LONG TEXT
# ==========================================================

def test_long_text():

    text = "Python " * 1000

    result = preprocess_text(text)

    assert len(result) > 0


# ==========================================================
# END OF FILE
# ==========================================================