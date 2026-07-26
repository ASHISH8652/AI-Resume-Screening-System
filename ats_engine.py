"""
=========================================================
ATS Scoring Engine
AI Resume Screening System
=========================================================

Computes the four component scores that make up the overall
ATS score, and combines them.

Fix history (for context — see README "What was broken"):
  - keyword_similarity used to receive raw TEXT but call
    cosine_similarity() directly on it, which requires
    numeric vectors. It now vectorizes internally using the
    project's fitted TF-IDF vectorizer.
  - skill_match expects a LIST of required skills (already
    extracted from the job description), not the raw job
    description string.
  - resume_quality returns a (score, found_sections) tuple.
    Callers must unpack both values.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

from sklearn.metrics.pairwise import cosine_similarity


def keyword_similarity(cleaned_resume_text: str, cleaned_jd_text: str, vectorizer) -> float:
    """
    Cosine similarity between the resume and the job description,
    in the TF-IDF space the classifier was trained on.

    Parameters
    ----------
    cleaned_resume_text : str
        Resume text after `preprocessing.preprocess_text`.
    cleaned_jd_text : str
        Job description text after `preprocessing.preprocess_text`.
    vectorizer
        The fitted TfidfVectorizer (loaded from models/tfidf.pkl).

    Returns
    -------
    float
        Similarity as a percentage, 0-100.
    """

    if not cleaned_resume_text or not cleaned_jd_text:
        return 0.0

    resume_vector = vectorizer.transform([cleaned_resume_text])
    jd_vector = vectorizer.transform([cleaned_jd_text])

    similarity = cosine_similarity(resume_vector, jd_vector)[0][0]

    return round(float(similarity) * 100, 2)


def skill_match(detected_skills: list[str], required_skills: list[str]) -> float:
    """
    Percentage of the job's required skills that were found in the resume.

    Parameters
    ----------
    detected_skills : list[str]
        Skills found in the resume (from `skill_extractor.extract_skills`).
    required_skills : list[str]
        Skills found in the job description — NOT the raw job
        description text. Extract these first with
        `skill_extractor.extract_skills(jd_text, skills_database)`.

    Returns
    -------
    float
        0-100. Returns 0 if no required skills could be identified,
        since a match rate against zero requirements is undefined.
    """

    if not required_skills:
        return 0.0

    detected_lower = {skill.lower() for skill in detected_skills}
    required_lower = {skill.lower() for skill in required_skills}

    matched = len(detected_lower & required_lower)

    return round((matched / len(required_lower)) * 100, 2)


def resume_quality(text: str) -> tuple[float, list[str]]:
    """
    Score a resume on whether standard sections are present.

    Returns
    -------
    (score, found_sections) : tuple[float, list[str]]
        `score` is 0-100. `found_sections` lists which of the
        checked section keywords were found — callers that only
        want the score must still unpack the tuple, e.g.:
            quality_score, _ = resume_quality(resume_text)
    """

    sections = [
        "education", "experience", "project", "projects", "skills",
        "certification", "certifications", "internship", "objective",
        "summary",
    ]

    if not text:
        return 0.0, []

    text_lower = text.lower()

    found_sections = [section for section in sections if section in text_lower]

    # 10 points per distinct concept found; "project"/"projects" and
    # "certification"/"certifications" count once each so the score
    # tops out at 100 rather than double-counting a plural.
    concepts_found = {
        s.rstrip("s") if s in ("projects", "certifications") else s
        for s in found_sections
    }

    score = min(len(concepts_found) * 10, 100)

    return float(score), found_sections


def resume_length_score(length: int) -> float:
    """Score based on resume character count — too short is penalized."""

    if length >= 4000:
        return 100.0
    if length >= 3000:
        return 90.0
    if length >= 2000:
        return 80.0
    if length >= 1000:
        return 70.0
    return 50.0


def overall_ats_score(
    skill_score: float,
    keyword_score: float,
    quality_score: float,
    length_score: float,
) -> float:
    """
    Weighted combination of the four component scores:
    skill match matters most, then keyword overlap, then
    section completeness, then raw length.
    """

    score = (
        skill_score * 0.40
        + keyword_score * 0.30
        + quality_score * 0.20
        + length_score * 0.10
    )

    return round(score, 2)
