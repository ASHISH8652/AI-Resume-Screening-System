"""
=========================================================
Unit Tests — PDF Parser
AI Resume Screening System
=========================================================

Author : Ashish Kumar Prusty
=========================================================
"""

import pytest

from config import SAMPLE_RESUME_PATH
from pdf_parser import extract_text_from_pdf


def test_extract_text_returns_string():
    text = extract_text_from_pdf(SAMPLE_RESUME_PATH)
    assert isinstance(text, str)


def test_pdf_text_not_empty():
    text = extract_text_from_pdf(SAMPLE_RESUME_PATH)
    assert len(text.strip()) > 0


def test_resume_contains_expected_sections():
    text = extract_text_from_pdf(SAMPLE_RESUME_PATH).lower()
    keywords = ["education", "skills", "project", "experience"]
    assert any(keyword in text for keyword in keywords)


def test_invalid_pdf_path_raises():
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf("this_file_does_not_exist.pdf")


def test_wrong_extension_raises(tmp_path):
    fake_file = tmp_path / "resume.txt"
    fake_file.write_text("Hello World")

    with pytest.raises(Exception):
        extract_text_from_pdf(fake_file)


def test_multiple_calls_are_consistent():
    text1 = extract_text_from_pdf(SAMPLE_RESUME_PATH)
    text2 = extract_text_from_pdf(SAMPLE_RESUME_PATH)
    assert text1 == text2


def test_reasonable_length():
    text = extract_text_from_pdf(SAMPLE_RESUME_PATH)
    assert len(text) > 100
