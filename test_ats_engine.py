"""
=========================================================
Unit Tests — ATS Engine
AI Resume Screening System
=========================================================

These specifically cover the bugs found in the original
project, so they can't silently come back:
  - keyword_similarity crashed on raw text (needed vectors)
  - skill_match needs a LIST of required skills, not raw text
  - resume_quality returns a tuple, not a bare score

Author : Ashish Kumar Prusty
=========================================================
"""

from sklearn.feature_extraction.text import TfidfVectorizer

from ats_engine import (
    keyword_similarity,
    overall_ats_score,
    resume_length_score,
    resume_quality,
    skill_match,
)


def _fitted_vectorizer():
    vectorizer = TfidfVectorizer()
    vectorizer.fit([
        "python machine learning pandas numpy scikit learn",
        "java spring boot hibernate microservices",
        "data science statistics sql visualization",
    ])
    return vectorizer


def test_keyword_similarity_accepts_text_not_vectors():
    """This is the exact scenario that crashed with InvalidParameterError."""

    vectorizer = _fitted_vectorizer()

    score = keyword_similarity(
        "python machine learning pandas",
        "looking for python data scientist with pandas",
        vectorizer,
    )

    assert isinstance(score, float)
    assert 0 <= score <= 100


def test_keyword_similarity_identical_text_is_high():
    vectorizer = _fitted_vectorizer()
    text = "python machine learning pandas numpy"

    score = keyword_similarity(text, text, vectorizer)

    assert score > 90


def test_keyword_similarity_empty_text_returns_zero():
    vectorizer = _fitted_vectorizer()
    assert keyword_similarity("", "python", vectorizer) == 0.0
    assert keyword_similarity("python", "", vectorizer) == 0.0


def test_skill_match_takes_a_list_of_required_skills():
    """
    skill_match must receive a LIST of required skills already
    extracted from the job description — not the raw JD string.
    """

    detected = ["python", "sql", "pandas"]
    required = ["python", "sql", "docker", "aws"]

    score = skill_match(detected, required)

    assert score == 50.0  # 2 of 4 required skills found


def test_skill_match_no_required_skills_returns_zero():
    assert skill_match(["python"], []) == 0.0


def test_resume_quality_returns_a_tuple():
    """
    resume_quality must return (score, found_sections) — a caller
    that treats it as a bare score is the exact bug this guards.
    """

    result = resume_quality("Education: BTech. Experience: intern. Skills: Python.")

    assert isinstance(result, tuple)
    assert len(result) == 2

    score, sections = result
    assert isinstance(score, float)
    assert isinstance(sections, list)


def test_resume_quality_empty_text():
    score, sections = resume_quality("")
    assert score == 0.0
    assert sections == []


def test_overall_ats_score_weights_sum_correctly():
    # all component scores at 100 should give overall 100
    assert overall_ats_score(100, 100, 100, 100) == 100.0
    # all zero should give zero
    assert overall_ats_score(0, 0, 0, 0) == 0.0


def test_resume_length_score_bands():
    assert resume_length_score(5000) == 100.0
    assert resume_length_score(500) == 50.0
